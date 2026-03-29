from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score


def calculate_gini(y_true: pd.Series, y_score: np.ndarray) -> float:
    """
    Вычисляет коэффициент Gini через ROC-AUC.

    Parameters
    ----------
    y_true : pd.Series
        Истинные бинарные метки.
    y_score : np.ndarray
        Предсказанные вероятности положительного класса.

    Returns
    -------
    float
        Значение коэффициента Gini.
    """
    return 2 * roc_auc_score(y_true, y_score) - 1


def calculate_ks(y_true: pd.Series, y_score: np.ndarray) -> float:
    """
    Вычисляет статистику Колмогорова — Смирнова (KS).

    Parameters
    ----------
    y_true : pd.Series
        Истинные бинарные метки.
    y_score : np.ndarray
        Предсказанные вероятности положительного класса.

    Returns
    -------
    float
        Значение KS-статистики.
    """
    df_ks = pd.DataFrame({"target": y_true, "score": y_score}).sort_values("score")
    bad = (df_ks["target"] == 1).astype(int)
    good = (df_ks["target"] == 0).astype(int)

    cum_bad = bad.cumsum() / bad.sum()
    cum_good = good.cumsum() / good.sum()

    return float(np.max(np.abs(cum_bad - cum_good)))


def build_catboost_model(
    random_state: int = 42,
    use_gpu: bool = False,
    iterations: int = 1000,
    learning_rate: float = 0.05,
    depth: int = 6,
    verbose: int = 100,
) -> CatBoostClassifier:
    """
    Создаёт CatBoostClassifier с параметрами по умолчанию для скоринговой задачи.

    Parameters
    ----------
    random_state : int, default=42
        Значение random seed.
    use_gpu : bool, default=False
        Использовать ли GPU.
    iterations : int, default=1000
        Количество итераций.
    learning_rate : float, default=0.05
        Скорость обучения.
    depth : int, default=6
        Глубина деревьев.
    verbose : int, default=100
        Частота логирования.

    Returns
    -------
    CatBoostClassifier
        Инициализированная модель CatBoost.
    """
    params: dict[str, Any] = {
        "iterations": iterations,
        "learning_rate": learning_rate,
        "depth": depth,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": random_state,
        "verbose": verbose,
        "use_best_model": True,
    }

    if use_gpu:
        params["task_type"] = "GPU"
        params["devices"] = "0"

    return CatBoostClassifier(**params)


def evaluate_binary_model(
    model: CatBoostClassifier,
    X: pd.DataFrame,
    y: pd.Series,
    cat_features: list[str] | None = None,
    prefix: str = "test",
) -> dict[str, float]:
    """
    Считает ключевые метрики бинарной классификации для обученной модели.

    Parameters
    ----------
    model : CatBoostClassifier
        Обученная модель.
    X : pd.DataFrame
        Матрица признаков.
    y : pd.Series
        Истинные метки.
    cat_features : list[str] | None, default=None
        Список категориальных признаков для Pool.
    prefix : str, default="test"
        Префикс в названиях метрик.

    Returns
    -------
    dict[str, float]
        Словарь с ROC-AUC, Gini и KS.
    """
    if cat_features is None:
        cat_features = X.select_dtypes(include=["object"]).columns.tolist()

    pool = Pool(X, y, cat_features=cat_features)
    y_score = model.predict_proba(pool)[:, 1]

    return {
        f"{prefix}_roc_auc": float(roc_auc_score(y, y_score)),
        f"{prefix}_gini": float(calculate_gini(y, y_score)),
        f"{prefix}_ks": float(calculate_ks(y, y_score)),
    }


def get_catboost_feature_importance(
    model: CatBoostClassifier,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Возвращает таблицу важности признаков CatBoost.

    Parameters
    ----------
    model : CatBoostClassifier
        Обученная модель.
    X : pd.DataFrame
        Признаки, соответствующие обучению модели.

    Returns
    -------
    pd.DataFrame
        Таблица с колонками feature и importance, отсортированная по убыванию.
    """
    importance_df = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": model.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False)

    return importance_df.reset_index(drop=True)