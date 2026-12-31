from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from config import FEATURE_COLUMNS, RAW_DATA_FILE, RANDOM_STATE, TARGET_COLUMN


def generate_synthetic_credit_data(
    n_samples: int = 8000,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Membentuk dataset simulasi kredit realistis (bukan data nasabah aktual)."""
    rng = np.random.default_rng(random_state)

    person_age = np.clip(rng.normal(33, 9.5, n_samples).round(0), 20, 70)
    person_income = np.exp(rng.normal(10.85, 0.58, n_samples)).round(0)
    person_emp_length = np.clip(
        (person_age - 20) * rng.uniform(0.15, 0.65, n_samples), 0, 35
    ).round(1)
    loan_amnt = np.clip(
        person_income * rng.uniform(0.05, 0.55, n_samples), 1000, 50000
    ).round(0)
    loan_percent_income = np.round(loan_amnt / np.maximum(person_income, 1.0), 4)
    loan_int_rate = np.clip(
        rng.normal(11.5, 3.2, n_samples) + (loan_percent_income * 4.5),
        5.0,
        28.0,
    ).round(2)
    credit_score = np.clip(
        rng.normal(665, 68, n_samples) - (loan_percent_income * 45),
        300,
        850,
    ).round(0)
    previous_defaults = rng.choice(
        [0, 1], size=n_samples, p=[0.84, 0.16]
    )

    # Log-odds realistis untuk probabilitas gagal bayar
    logits = (
        -3.1
        + 2.8 * loan_percent_income
        + 0.11 * (loan_int_rate - 11.5)
        - 0.012 * (credit_score - 665)
        + 1.35 * previous_defaults
        - 0.025 * person_emp_length
        - 0.012 * (person_age - 33)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    loan_status = rng.binomial(1, probs)

    df = pd.DataFrame(
        {
            "person_age": person_age,
            "person_income": person_income,
            "person_emp_length": person_emp_length,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "credit_score": credit_score,
            "previous_defaults": previous_defaults,
            TARGET_COLUMN: loan_status,
        }
    )

    # Suntikkan missing values, outlier, dan duplikat terkendali untuk uji preprocessing
    miss_idx_emp = rng.choice(n_samples, size=int(0.03 * n_samples), replace=False)
    miss_idx_int = rng.choice(n_samples, size=int(0.025 * n_samples), replace=False)
    df.loc[miss_idx_emp, "person_emp_length"] = np.nan
    df.loc[miss_idx_int, "loan_int_rate"] = np.nan

    outlier_idx = rng.choice(n_samples, size=15, replace=False)
    df.loc[outlier_idx, "person_income"] *= 6.5

    duplicates = df.sample(n=25, random_state=random_state)
    df = pd.concat([df, duplicates], ignore_index=True)
    return df


def load_credit_data(
    csv_path: Path = RAW_DATA_FILE,
    use_synthetic_fallback: bool = True,
    n_synthetic_samples: int = 8000,
) -> Tuple[pd.DataFrame, bool]:
    """Memuat dataset CSV publik jika tersedia; jika tidak, memakai data simulasi."""
    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
            missing_cols = required - set(df.columns)
            if missing_cols:
                raise ValueError(f"Kolom wajib tidak ditemukan: {sorted(missing_cols)}")
            return df, False
        except Exception as exc:
            if not use_synthetic_fallback:
                raise RuntimeError(f"Gagal memuat dataset {csv_path}: {exc}") from exc

    if not use_synthetic_fallback:
        raise FileNotFoundError(f"File dataset tidak ditemukan di {csv_path}")

    df_synth = generate_synthetic_credit_data(n_samples=n_synthetic_samples)
    return df_synth, True