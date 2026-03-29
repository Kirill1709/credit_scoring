from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from src.features import add_application_features
from src.preprocessing import transform_application


ARTIFACTS_PATH = Path("artifacts/credit_scoring")

model = CatBoostClassifier()
model.load_model(ARTIFACTS_PATH / "catboost_model.cbm")

with open(ARTIFACTS_PATH / "preprocessing_stats.json", "r", encoding="utf-8") as f:
    preproc_stats = json.load(f)

with open(ARTIFACTS_PATH / "feature_names.json", "r", encoding="utf-8") as f:
    feature_names = json.load(f)

with open(ARTIFACTS_PATH / "cat_feature_names.json", "r", encoding="utf-8") as f:
    cat_feature_names = json.load(f)

numeric_feature_names = [
    col for col in feature_names if col not in cat_feature_names
]


def _get_missing_fields(data: dict[str, Any]) -> list[str]:
    """
    Возвращает список признаков из train-space, которых нет во входном запросе.
    """
    return [col for col in feature_names if col not in data and col != "SK_ID_CURR"]


def _calculate_input_completeness(data: dict[str, Any]) -> float:
    """
    Доля признаков, которые пользователь передал явно.
    """
    usable_feature_names = [col for col in feature_names if col != "SK_ID_CURR"]
    provided_count = sum(1 for col in usable_feature_names if col in data)
    total_count = len(usable_feature_names)

    if total_count == 0:
        return 0.0

    return float(provided_count / total_count)


def _align_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Приводит входные признаки к тому же набору и порядку колонок,
    который использовался при обучении модели.
    """
    df = df.copy()

    for col in feature_names:
        if col not in df.columns:
            if col in cat_feature_names:
                df[col] = "Unknown"
            else:
                df[col] = np.nan

    extra_cols = [col for col in df.columns if col not in feature_names]
    if extra_cols:
        df = df.drop(columns=extra_cols, errors="ignore")

    df = df[feature_names]

    for col in numeric_feature_names:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in cat_feature_names:
        df[col] = df[col].astype("object").fillna("Unknown")

    return df


def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = transform_application(df, preproc_stats)
    df = add_application_features(df)
    df = df.drop(columns=["SK_ID_CURR"], errors="ignore")
    df = _align_features(df)
    return df


def predict_one(data: dict[str, Any]) -> dict[str, Any]:
    missing_fields = _get_missing_fields(data)
    input_completeness = _calculate_input_completeness(data)

    df = pd.DataFrame([data])
    df_prepared = _prepare_dataframe(df)

    pool = Pool(df_prepared, cat_features=cat_feature_names)
    score = model.predict_proba(pool)[:, 1][0]

    return {
        "score": float(score),
        "missing_fields": missing_fields,
        "missing_fields_count": len(missing_fields),
        "input_completeness": input_completeness,
    }


def predict_batch(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    df = pd.DataFrame(items)
    df_prepared = _prepare_dataframe(df)

    pool = Pool(df_prepared, cat_features=cat_feature_names)
    scores = model.predict_proba(pool)[:, 1]

    results: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        missing_fields = _get_missing_fields(item)
        input_completeness = _calculate_input_completeness(item)

        results.append(
            {
                "index": idx,
                "score": float(scores[idx]),
                "missing_fields": missing_fields,
                "missing_fields_count": len(missing_fields),
                "input_completeness": input_completeness,
            }
        )

    return results