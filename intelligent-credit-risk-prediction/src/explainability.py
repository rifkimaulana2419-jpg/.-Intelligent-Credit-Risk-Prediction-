from __future__ import annotations

from typing import Any, Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from config import FIGURES_DIR
from src.feature_engineering import CreditFeatureEngineer


def _get_transformed_matrix_and_names(
    pipeline: Any,
    feature_engineer: CreditFeatureEngineer,
    X_raw: pd.DataFrame,
) -> Tuple[np.ndarray, list]:
    """Mengambil matriks fitur yang sudah ditransformasi oleh pipeline."""
    X_fe = feature_engineer.transform(X_raw)
    prep = pipeline.named_steps["prep"]
    X_trans = prep.transform(X_fe)
    try:
        feature_names = list(prep.get_feature_names_out())
    except Exception:
        feature_names = [f"feat_{i}" for i in range(X_trans.shape[1])]
    return np.asarray(X_trans, dtype=float), feature_names


def generate_global_shap_summary(
    pipeline: Any,
    feature_engineer: CreditFeatureEngineer,
    X_sample_raw: pd.DataFrame,
    model_name: str = "XGBoost",
) -> Dict[str, Any]:
    """Menghasilkan SHAP summary plot dan peringkat fitur paling berpengaruh."""
    X_trans, feature_names = _get_transformed_matrix_and_names(
        pipeline, feature_engineer, X_sample_raw
    )
    clf = pipeline.named_steps["clf"]

    if model_name == "XGBoost" or hasattr(clf, "get_booster"):
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_trans)
    elif model_name == "Random Forest":
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_trans)
        shap_values = raw_shap[1] if isinstance(raw_shap, list) else raw_shap
        if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
    else:
        explainer = shap.LinearExplainer(clf, X_trans)
        shap_values = explainer.shap_values(X_trans)

    shap_arr = np.asarray(shap_values, dtype=float)
    mean_abs = np.abs(shap_arr).mean(axis=0)
    ranking_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False)

    plt.figure(figsize=(8, 5))
    shap.summary_plot(
        shap_arr,
        X_trans,
        feature_names=feature_names,
        show=False,
    )
    plt.tight_layout()
    summary_path = FIGURES_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "summary_path": str(summary_path),
        "feature_ranking": ranking_df.to_dict(orient="records"),
    }


def explain_single_applicant(
    pipeline: Any,
    feature_engineer: CreditFeatureEngineer,
    applicant_df: pd.DataFrame,
    background_df: pd.DataFrame,
    model_name: str = "XGBoost",
) -> pd.DataFrame:
    """Menjelaskan kontribusi fitur (meningkatkan/menurunkan risiko) untuk 1 nasabah."""
    X_bg, feature_names = _get_transformed_matrix_and_names(
        pipeline, feature_engineer, background_df
    )
    X_app, _ = _get_transformed_matrix_and_names(
        pipeline, feature_engineer, applicant_df
    )
    clf = pipeline.named_steps["clf"]

    if model_name == "XGBoost" or hasattr(clf, "get_booster"):
        explainer = shap.TreeExplainer(clf)
        shap_vals = explainer.shap_values(X_app)[0]
    elif model_name == "Random Forest":
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_app)
        if isinstance(raw_vals, list):
            shap_vals = raw_vals[1][0]
        else:
            arr = np.asarray(raw_vals)
            shap_vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]
    else:
        explainer = shap.LinearExplainer(clf, X_bg)
        shap_vals = explainer.shap_values(X_app)[0]

    df_exp = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": np.asarray(shap_vals, dtype=float),
        }
    )
    df_exp["impact_direction"] = np.where(
        df_exp["shap_value"] >= 0, "Meningkatkan Risiko", "Menurunkan Risiko"
    )
    df_exp["abs_impact"] = df_exp["shap_value"].abs()
    return df_exp.sort_values("abs_impact", ascending=False).reset_index(drop=True)