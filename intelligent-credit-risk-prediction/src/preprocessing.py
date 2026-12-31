from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE
from src.feature_engineering import CreditFeatureEngineer


def clean_raw_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Membersihkan duplikat, baris target kosong, serta merapikan tipe dasar."""
    initial_rows = len(df)
    cleaned = df.drop_duplicates().copy()
    duplicates_removed = initial_rows - len(cleaned)

    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    for col in FEATURE_COLUMNS:
        if col in cleaned.columns and pd.api.types.is_numeric_dtype(cleaned[col]):
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Cegah nilai umur/pinjaman tidak masuk akal pada tahap pembersihan awal
    cleaned = cleaned[
        (cleaned["person_age"] >= 18)
        & (cleaned["person_age"] <= 100)
        & (cleaned["person_income"] > 0)
        & (cleaned["loan_amnt"] > 0)
    ].copy()

    stats = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "final_rows": len(cleaned),
    }
    return cleaned, stats


def detect_outliers_iqr(df: pd.DataFrame) -> Dict[str, int]:
    """Menghitung jumlah outlier per fitur numerik menggunakan metode IQR."""
    counts: Dict[str, int] = {}
    numeric_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    for col in numeric_cols:
        series = df[col].dropna()
        if series.empty:
            counts[col] = 0
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        counts[col] = int(((series < lower) | (series > upper)).sum())
    return counts


def split_train_test(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Membagi data secara stratified sebelum fitting preprocessor/SMOTE."""
    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].copy()
    y = df[TARGET_COLUMN].copy()

    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def build_preprocessor(X_train: pd.DataFrame) -> ColumnTransformer:
    """Membangun ColumnTransformer untuk fitur numerik dan kategorikal (jika ada)."""
    categorical_cols = [
        c for c in X_train.columns if X_train[c].dtype == "object" or str(X_train[c].dtype) == "category"
    ]
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    transformers = [("num", numeric_pipeline, numeric_cols)]

    if categorical_cols:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")