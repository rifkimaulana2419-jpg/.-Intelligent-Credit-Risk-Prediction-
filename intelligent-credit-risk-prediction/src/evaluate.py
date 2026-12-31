from __future__ import annotations

import json
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from config import FIGURES_DIR, METRICS_REPORT_FILE, RISK_THRESHOLD
from src.feature_engineering import CreditFeatureEngineer


def evaluate_models(
    models: Dict[str, Any],
    feature_engineer: CreditFeatureEngineer,
    X_test_raw: pd.DataFrame,
    y_test: pd.Series,
    threshold: float = RISK_THRESHOLD,
) -> Dict[str, Any]:
    """Mengevaluasi seluruh model dan menyimpan grafik ROC, PR-Curve, dan Confusion Matrix."""
    X_test_fe = feature_engineer.transform(X_test_raw)
    y_true = y_test.to_numpy()

    results: Dict[str, Any] = {}
    roc_fig, roc_ax = plt.subplots(figsize=(7, 5))
    pr_fig, pr_ax = plt.subplots(figsize=(7, 5))

    for name, model in models.items():
        y_proba = model.predict_proba(X_test_fe)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        cm = confusion_matrix(y_true, y_pred)
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_true, y_proba)),
            "pr_auc": float(average_precision_score(y_true, y_proba)),
            "confusion_matrix": cm.tolist(),
        }
        results[name] = metrics

        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_ax.plot(fpr, tpr, label=f"{name} (AUC={metrics['roc_auc']:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        pr_ax.plot(rec, prec, label=f"{name} (AP={metrics['pr_auc']:.3f})")

        fig_cm, ax_cm = plt.subplots(figsize=(4.5, 3.8))
        im = ax_cm.imshow(cm, cmap="Blues")
        fig_cm.colorbar(im, ax=ax_cm)
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["No Default (0)", "Default (1)"])
        ax_cm.set_yticklabels(["No Default (0)", "Default (1)"])
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        ax_cm.set_title(f"Confusion Matrix - {name}")
        for r in range(2):
            for c in range(2):
                ax_cm.text(c, r, str(cm[r, c]), ha="center", va="center", color="black")
        fig_cm.tight_layout()
        safe_name = name.lower().replace(" ", "_")
        fig_cm.savefig(FIGURES_DIR / f"cm_{safe_name}.png", dpi=150)
        plt.close(fig_cm)

    roc_ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    roc_ax.set_title("ROC Curve Comparison")
    roc_ax.set_xlabel("False Positive Rate")
    roc_ax.set_ylabel("True Positive Rate")
    roc_ax.legend()
    roc_fig.tight_layout()
    roc_fig.savefig(FIGURES_DIR / "roc_comparison.png", dpi=150)
    plt.close(roc_fig)

    pr_ax.set_title("Precision-Recall Curve Comparison")
    pr_ax.set_xlabel("Recall")
    pr_ax.set_ylabel("Precision")
    pr_ax.legend()
    pr_fig.tight_layout()
    pr_fig.savefig(FIGURES_DIR / "pr_comparison.png", dpi=150)
    plt.close(pr_fig)

    # Pilih model terbaik berdasarkan PR-AUC lalu Recall (prioritas deteksi gagal bayar)
    best_model_name = max(
        results.keys(),
        key=lambda m: (results[m]["pr_auc"], results[m]["recall"], results[m]["f1_score"]),
    )

    payload = {
        "threshold": threshold,
        "best_model": best_model_name,
        "models": results,
    }
    with open(METRICS_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload