from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.data_loading import (
    load_application_train,
    load_bureau,
    load_previous_application,
)
from src.features import add_application_features
from src.preprocessing import fit_application_preprocessor, transform_application


RANDOM_STATE = 42
TEST_SIZE = 0.2
VALID_SIZE = 0.2
TARGET_COL = "TARGET"
ID_COL = "SK_ID_CURR"
DEFAULT_ARTIFACTS_DIR = Path("../artifacts") / "credit_scoring"


def calculate_gini(y_true: pd.Series, y_score: np.ndarray) -> float:
    return 2 * roc_auc_score(y_true, y_score) - 1


def calculate_ks(y_true: pd.Series, y_score: np.ndarray) -> float:
    df_ks = pd.DataFrame({"target": y_true, "score": y_score}).sort_values("score")
    bad = (df_ks["target"] == 1).astype(int)
    good = (df_ks["target"] == 0).astype(int)

    cum_bad = bad.cumsum() / bad.sum()
    cum_good = good.cumsum() / good.sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def build_catboost_model(random_state: int = RANDOM_STATE, use_gpu: bool = False) -> CatBoostClassifier:
    params: dict[str, Any] = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": random_state,
        "verbose": 100,
        "use_best_model": True,
    }

    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"

    return CatBoostClassifier(**params)


def add_bureau_features(application: pd.DataFrame, bureau: pd.DataFrame) -> pd.DataFrame:
    """Добавляет расширенные агрегаты по bureau.

    Здесь используются только исторические данные клиента, без таргета.
    Это безопасно с точки зрения leakage.
    """
    bureau_agg = bureau.groupby(ID_COL).agg({
        "DAYS_CREDIT": ["mean", "min", "max", "std"],
        "AMT_CREDIT_SUM": ["mean", "sum", "max"],
        "AMT_CREDIT_SUM_DEBT": ["mean", "sum", "max"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean", "max"],
        "CREDIT_DAY_OVERDUE": ["mean", "max"],
        "CNT_CREDIT_PROLONG": ["sum"],
    })

    bureau_agg.columns = [
        "BUREAU_" + "_".join(map(str, col)).upper() for col in bureau_agg.columns.to_flat_index()
    ]
    bureau_agg = bureau_agg.reset_index()

    return application.merge(bureau_agg, on=ID_COL, how="left")


def add_previous_application_features(application: pd.DataFrame, previous_application: pd.DataFrame) -> pd.DataFrame:
    """Добавляет агрегаты по previous_application."""
    prev_agg = previous_application.groupby(ID_COL).agg({
        "AMT_APPLICATION": ["mean", "max"],
        "AMT_CREDIT": ["mean", "max"],
        "AMT_ANNUITY": ["mean", "max"],
        "CNT_PAYMENT": ["mean", "max"],
        "DAYS_DECISION": ["mean", "min", "max"],
    })

    prev_agg.columns = [
        "PREV_" + "_".join(map(str, col)).upper() for col in prev_agg.columns.to_flat_index()
    ]
    prev_agg = prev_agg.reset_index()

    return application.merge(prev_agg, on=ID_COL, how="left")


def prepare_dataset(use_bureau: bool = True, use_previous_application: bool = True) -> pd.DataFrame:
    print("[1/7] Загружаю application_train...")
    application = load_application_train()

    if use_bureau:
        print("[2/7] Загружаю bureau и строю агрегаты...")
        bureau = load_bureau()
        application = add_bureau_features(application, bureau)
    else:
        print("[2/7] Bureau пропущен.")

    if use_previous_application:
        print("[3/7] Загружаю previous_application и строю агрегаты...")
        previous_application = load_previous_application()
        application = add_previous_application_features(application, previous_application)
    else:
        print("[3/7] Previous_application пропущен.")

    print(f"Итоговая форма датасета: {application.shape}")
    return application


def split_train_valid_test(
    df: pd.DataFrame,
    target_col: str = TARGET_COL,
    test_size: float = TEST_SIZE,
    valid_size: float = VALID_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    X = df.drop(columns=[target_col], errors="ignore")
    y = df[target_col]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full,
        y_train_full,
        test_size=valid_size,
        stratify=y_train_full,
        random_state=random_state,
    )

    return X_train, X_valid, X_test, y_train, y_valid, y_test


def preprocess_and_engineer(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    print("[4/7] Fit preprocessing только на train...")
    preproc_stats = fit_application_preprocessor(X_train)

    X_train = transform_application(X_train, preproc_stats)
    X_valid = transform_application(X_valid, preproc_stats)
    X_test = transform_application(X_test, preproc_stats)

    print("[5/7] Добавляю производные признаки...")
    X_train = add_application_features(X_train)
    X_valid = add_application_features(X_valid)
    X_test = add_application_features(X_test)

    X_train = X_train.drop(columns=[ID_COL], errors="ignore")
    X_valid = X_valid.drop(columns=[ID_COL], errors="ignore")
    X_test = X_test.drop(columns=[ID_COL], errors="ignore")

    return X_train, X_valid, X_test, preproc_stats


def train_model(
    X_train: pd.DataFrame,
    X_valid: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_valid: pd.Series,
    y_test: pd.Series,
    use_gpu: bool,
) -> tuple[CatBoostClassifier, dict[str, float], np.ndarray, list[str]]:
    print("[6/7] Обучаю CatBoost...")
    cat_features = X_train.select_dtypes(include=["object"]).columns.tolist()

    train_pool = Pool(X_train, y_train, cat_features=cat_features)
    valid_pool = Pool(X_valid, y_valid, cat_features=cat_features)
    test_pool = Pool(X_test, y_test, cat_features=cat_features)

    model = build_catboost_model(use_gpu=use_gpu)
    model.fit(train_pool, eval_set=valid_pool)

    train_score = model.predict_proba(train_pool)[:, 1]
    valid_score = model.predict_proba(valid_pool)[:, 1]
    test_score = model.predict_proba(test_pool)[:, 1]

    metrics = {
        "train_roc_auc": float(roc_auc_score(y_train, train_score)),
        "valid_roc_auc": float(roc_auc_score(y_valid, valid_score)),
        "test_roc_auc": float(roc_auc_score(y_test, test_score)),
        "test_gini": float(calculate_gini(y_test, test_score)),
        "test_ks": float(calculate_ks(y_test, test_score)),
    }

    return model, metrics, test_score, cat_features


def save_artifacts(
    model: CatBoostClassifier,
        metrics: dict[str, float],
        artifacts_dir: Path,
        feature_names: list[str],
        cat_feature_names: list[str],
        preproc_stats: dict[str, Any],
    ) -> None:
    print("[7/7] Сохраняю артефакты...")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model.save_model(str(artifacts_dir / "catboost_model.cbm"))

    with open(artifacts_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    with open(artifacts_dir / "feature_names.json", "w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=False, indent=2)

    with open(artifacts_dir / "cat_feature_names.json", "w", encoding="utf-8") as f:
        json.dump(cat_feature_names, f, ensure_ascii=False, indent=2)

    with open(artifacts_dir / "preprocessing_stats.json", "w", encoding="utf-8") as f:
        json.dump(preproc_stats, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение финальной скоринговой CatBoost-модели")
    parser.add_argument("--use-gpu", action="store_true", help="Использовать GPU для обучения CatBoost")
    parser.add_argument("--no-bureau", action="store_true", help="Не использовать признаки из bureau")
    parser.add_argument(
        "--no-prev-app",
        action="store_true",
        help="Не использовать признаки из previous_application",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Папка для сохранения модели и метрик",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = prepare_dataset(
        use_bureau=not args.no_bureau,
        use_previous_application=not args.no_prev_app,
    )

    X_train, X_valid, X_test, y_train, y_valid, y_test = split_train_valid_test(df)
    print(f"Train shape: {X_train.shape}")
    print(f"Valid shape: {X_valid.shape}")
    print(f"Test shape:  {X_test.shape}")

    X_train, X_valid, X_test, preproc_stats = preprocess_and_engineer(X_train, X_valid, X_test)

    model, metrics, _, cat_feature_names = train_model(
        X_train=X_train,
        X_valid=X_valid,
        X_test=X_test,
        y_train=y_train,
        y_valid=y_valid,
        y_test=y_test,
        use_gpu=args.use_gpu,
    )

    print("Метрики:")
    for metric_name, metric_value in metrics.items():
        print(f"  {metric_name}: {metric_value:.6f}")

    save_artifacts(
        model=model,
        metrics=metrics,
        artifacts_dir=args.artifacts_dir,
        feature_names=X_train.columns.tolist(),
        cat_feature_names=cat_feature_names,
        preproc_stats=preproc_stats,
    )

    print(f"Готово. Артефакты сохранены в: {args.artifacts_dir.resolve()}")


if __name__ == "__main__":
    main()
