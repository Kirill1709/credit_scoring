from __future__ import annotations

import numpy as np
import pandas as pd


def add_application_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет базовые производные признаки для application_train.

    Создаются признаки, отражающие:
    - долговую нагрузку клиента
    - ежемесячную кредитную нагрузку
    - доход на одного члена семьи
    - соотношение суммы кредита и стоимости товара
    - возраст и стаж в годах

    Parameters
    ----------
    df : pd.DataFrame
        Подготовленный датафрейм application_train.

    Returns
    -------
    pd.DataFrame
        Копия датафрейма с новыми признаками.
    """
    df = df.copy()

    # Чтобы избежать деления на ноль, заменяем нули на NaN во временных вычислениях
    income = df["AMT_INCOME_TOTAL"].replace(0, np.nan) if "AMT_INCOME_TOTAL" in df.columns else None
    annuity = df["AMT_ANNUITY"] if "AMT_ANNUITY" in df.columns else None
    credit = df["AMT_CREDIT"] if "AMT_CREDIT" in df.columns else None
    goods_price = df["AMT_GOODS_PRICE"].replace(0, np.nan) if "AMT_GOODS_PRICE" in df.columns else None
    family_members = df["CNT_FAM_MEMBERS"].replace(0, np.nan) if "CNT_FAM_MEMBERS" in df.columns else None

    # Финансовые коэффициенты
    if credit is not None and income is not None:
        df["credit_to_income"] = credit / income

    if annuity is not None and income is not None:
        df["annuity_to_income"] = annuity / income

    if income is not None and family_members is not None:
        df["income_per_person"] = income / family_members

    if credit is not None and goods_price is not None:
        df["credit_to_goods_ratio"] = credit / goods_price

    # Возраст и стаж в годах
    if "DAYS_BIRTH" in df.columns:
        df["age_years"] = np.abs(df["DAYS_BIRTH"]) / 365

    if "DAYS_EMPLOYED" in df.columns:
        df["employment_years"] = np.abs(df["DAYS_EMPLOYED"]) / 365

    # Дополнительный интерпретируемый коэффициент
    if "DAYS_EMPLOYED" in df.columns and "DAYS_BIRTH" in df.columns:
        birth_abs = np.abs(df["DAYS_BIRTH"]).replace(0, np.nan)
        emp_abs = np.abs(df["DAYS_EMPLOYED"])
        df["employment_to_age_ratio"] = emp_abs / birth_abs

    return df