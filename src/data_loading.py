from __future__ import annotations

from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = BASE_DIR / "data"


def load_application_train(data_dir: str | Path = DATA_RAW_DIR) -> pd.DataFrame:
    """
    Загружает таблицу application_train.csv.

    Parameters
    ----------
    data_dir : str | Path, default="data/raw"
        Папка с исходными данными.

    Returns
    -------
    pd.DataFrame
        Датафрейм application_train.
    """
    data_dir = Path(data_dir)
    return pd.read_csv(data_dir / "application_train.csv")


def load_bureau(data_dir: str | Path = DATA_RAW_DIR) -> pd.DataFrame:
    """
    Загружает таблицу bureau.csv.

    Parameters
    ----------
    data_dir : str | Path, default="data/raw"
        Папка с исходными данными.

    Returns
    -------
    pd.DataFrame
        Датафрейм bureau.
    """
    data_dir = Path(data_dir)
    return pd.read_csv(data_dir / "bureau.csv")


def load_previous_application(data_dir: str | Path = DATA_RAW_DIR) -> pd.DataFrame:
    """
    Загружает таблицу previous_application.csv.

    Parameters
    ----------
    data_dir : str | Path, default="data/raw"
        Папка с исходными данными.

    Returns
    -------
    pd.DataFrame
        Датафрейм previous_application.
    """
    data_dir = Path(data_dir)
    return pd.read_csv(data_dir / "previous_application.csv")