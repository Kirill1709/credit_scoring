from __future__ import annotations

import numpy as np
import pandas as pd


SOCIAL_CIRCLE_COLS = [
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE",
]

BUREAU_REQUEST_COLS = [
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_DAY",
    "AMT_REQ_CREDIT_BUREAU_WEEK",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
]

FINANCE_COLS = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
]

CLIP_COLS = BUREAU_REQUEST_COLS + [
    "OWN_CAR_AGE",
    "CNT_CHILDREN",
] + FINANCE_COLS

NAN_ABOVE_QUANTILE_COLS = SOCIAL_CIRCLE_COLS


def _get_existing_columns(df: pd.DataFrame, columns: list[str]) -> list[str]:
    return [col for col in columns if col in df.columns]


def fit_application_preprocessor(
    df: pd.DataFrame,
    upper_quantile: float = 0.99,
) -> dict:
    """
    Считает статистики preprocessing только на train-выборке.

    Parameters
    ----------
    df : pd.DataFrame
        Train-часть application_train без TARGET.
    upper_quantile : float, default=0.99
        Верхний квантиль для обработки выбросов.

    Returns
    -------
    dict
        Словарь со статистиками для transform_application().
    """
    train_df = df.copy()

    stats: dict = {
        "upper_quantile": upper_quantile,
        "clip_upper_bounds": {},
        "nan_upper_bounds": {},
        "numeric_fill_values": {},
        "categorical_fill_value": "Unknown",
        "missing_indicator_cols": [],
    }

    # 1. Сначала применяем special cases на train,
    # чтобы статистики считались уже по "очищенным" данным
    train_df = apply_special_cases(train_df)

    # 2. Пороги для признаков, где делаем replace with NaN above quantile
    for col in _get_existing_columns(train_df, NAN_ABOVE_QUANTILE_COLS):
        stats["nan_upper_bounds"][col] = train_df[col].quantile(upper_quantile)

    # 3. Пороги для clipping
    for col in _get_existing_columns(train_df, CLIP_COLS):
        stats["clip_upper_bounds"][col] = train_df[col].quantile(upper_quantile)

    # 4. Применяем outlier-правила к train,
    # чтобы missing indicators и fill values считались после всех замен
    transformed_train = apply_outlier_rules(train_df, stats)

    # 5. Для каких колонок нужен missing indicator
    numeric_cols = transformed_train.select_dtypes(include=[np.number]).columns.tolist()
    stats["missing_indicator_cols"] = [
        col for col in numeric_cols if transformed_train[col].isna().sum() > 0
    ]

    # 6. Значения для заполнения пропусков
    for col in numeric_cols:
        if transformed_train[col].isna().sum() > 0:
            stats["numeric_fill_values"][col] = transformed_train[col].median()

    return stats


def apply_special_cases(df: pd.DataFrame) -> pd.DataFrame:
    """
    Применяет специальные правила, не требующие fit:
    - DAYS_EMPLOYED == 365243 -> флаг + NaN
    - OWN_CAR_AGE: NaN -> 0
    """
    df = df.copy()

    if "DAYS_EMPLOYED" in df.columns:
        df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == 365243).astype(int)
        df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)

    if "OWN_CAR_AGE" in df.columns:
        df["OWN_CAR_AGE"] = df["OWN_CAR_AGE"].fillna(0)

    return df


def apply_outlier_rules(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """
    Применяет правила обработки выбросов по заранее рассчитанным порогам.
    """
    df = df.copy()

    # 1. Социальные признаки: слишком большие значения считаем ошибками
    for col, upper_value in stats["nan_upper_bounds"].items():
        if col in df.columns:
            df.loc[df[col] > upper_value, col] = np.nan

    # 2. Остальные признаки: clipping сверху
    for col, upper_value in stats["clip_upper_bounds"].items():
        if col in df.columns:
            df[col] = df[col].clip(upper=upper_value)

    return df


def add_missing_indicators_from_stats(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """
    Добавляет индикаторы пропусков только для тех колонок,
    где они были обнаружены на train.
    """
    df = df.copy()

    for col in stats["missing_indicator_cols"]:
        if col in df.columns:
            df[f"{col}_isna"] = df[col].isna().astype(int)

    return df


def fill_missing_values_from_stats(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """
    Заполняет пропуски по статистикам, рассчитанным на train.
    """
    df = df.copy()

    # Числовые
    for col, fill_value in stats["numeric_fill_values"].items():
        if col in df.columns:
            df[col] = df[col].fillna(fill_value)

    # Категориальные
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in categorical_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(stats["categorical_fill_value"])

    return df


def transform_application(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """
    Применяет preprocessing к любому датафрейму
    по статистикам, рассчитанным на train.
    """
    df = df.copy()

    df = apply_special_cases(df)
    df = apply_outlier_rules(df, stats)
    df = add_missing_indicators_from_stats(df, stats)
    df = fill_missing_values_from_stats(df, stats)

    return df


def preprocess_train_test(train_df: pd.DataFrame, test_df: pd.DataFrame, upper_quantile: float = 0.99,
                          ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Удобная обёртка:
    - считает статистики на train
    - применяет одинаковый preprocessing к train и test
    """
    stats = fit_application_preprocessor(train_df, upper_quantile=upper_quantile)
    train_processed = transform_application(train_df, stats)
    test_processed = transform_application(test_df, stats)

    return train_processed, test_processed, stats