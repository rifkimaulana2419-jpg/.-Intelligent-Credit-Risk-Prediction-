from __future__ import annotations

from typing import Any, Dict, Optional

import joblib
import pandas as pd

from config import FEATURE_COLUMNS, FEATURE_ENGINEER_FILE, MODEL_FILES, RISK_THRESHOLD


def load_trained_artifacts(model_name: str = "XGBoost"):
    """Memuat model tersimpan dan feature engineer secara konsisten."""
    if model_name not in MODEL_FILES:
        raise ValueError(f"Model tidak dikenal: {model_name}")
    model_path = MODEL_FILES[model_name]
    if not model_path.exists() or not FEATURE_ENGINEER_FILE.exists():
        raise FileNotFoundError(
            "Artefak model belum ditemukan. Jalankan `python main.py` terlebih dahulu."
        )
    model = joblib.load(model_path)
    fe = joblib.load(FEATURE_ENGINEER_FILE)
    return model, fe


def predict_credit_risk(
    applicant_data: Dict[str, Any],
    model_name: str = "XGBoost",
    threshold: float = RISK_THRESHOLD,
    model: Optional[Any] = None,
    feature_engineer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Memprediksi probabilitas gagal bayar dan kategori risiko satu nasabah."""
    if model is None or feature_engineer is None:
        model, feature_engineer = load_trained_artifacts(model_name=model_name)

    row = {col: applicant_data.get(col) for col in FEATURE_COLUMNS}
    df_input = pd.DataFrame([row])
    df_fe = feature_engineer.transform(df_input)

    proba_default = float(model.predict_proba(df_fe)[0, 1])
    risk_label = "High Risk" if proba_default >= threshold else "Low Risk"

    return {
        "model_name": model_name,
        "default_probability": proba_default,
        "default_percentage": round(proba_default * 100.0, 2),
        "risk_category": risk_label,
        "threshold": threshold,
        "input_dataframe": df_input,
    }