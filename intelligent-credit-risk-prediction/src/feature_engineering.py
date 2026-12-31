from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Menambahkan fitur turunan finansial tanpa kebocoran target."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        income_safe = df["person_income"].clip(lower=1.0)
        emp_safe = df["person_emp_length"].fillna(0.0).clip(lower=0.0)

        df["debt_service_burden"] = (
            df["loan_amnt"] * (df["loan_int_rate"] / 100.0)
        ) / income_safe
        df["income_per_emp_year"] = income_safe / (emp_safe + 1.0)
        df["credit_risk_index"] = (
            + df["loan_percent_income"].clip(0.0, 2.0)
            + (df["previous_defaults"] * 0.5)
        )
        df["log_loan_amnt"] = np.log1p(df["loan_amnt"].clip(lower=0.0))
        df["log_person_income"] = np.log1p(income_safe)
        return df