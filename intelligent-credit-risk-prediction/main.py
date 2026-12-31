from __future__ import annotations

import argparse

from config import SYNTHETIC_SAMPLE_SIZE, FEATURE_COLUMNS
from src.data_loader import load_credit_data
from src.evaluate import evaluate_models
from src.explainability import generate_global_shap_summary
from src.predict import load_trained_artifacts
from src.preprocessing import clean_raw_dataframe, detect_outliers_iqr, split_train_test
from src.train import train_all_models


def run_pipeline(n_iter: int = 6, cv_splits: int = 3, use_smote: bool = True) -> None:
    df_raw, is_synthetic = load_credit_data(n_synthetic_samples=SYNTHETIC_SAMPLE_SIZE)
    print(f"[DATA] Loaded {len(df_raw)} rows | synthetic={is_synthetic}")

    cleaned_df, clean_stats = clean_raw_dataframe(df_raw)
    print(f"[CLEAN] {clean_stats}")

    outliers = detect_outliers_iqr(cleaned_df)
    print(f"[OUTLIERS IQR] {outliers}")

    X_train, X_test, y_train, y_test = split_train_test(cleaned_df)
    print(f"[SPLIT] train={len(X_train)}, test={len(X_test)}")

    models = train_all_models(
        X_train,
        y_train,
        use_smote=use_smote,
        n_iter=n_iter,
        cv_splits=cv_splits,
    )

    _, fe = load_trained_artifacts("XGBoost")
    eval_report = evaluate_models(models, fe, X_test, y_test)
    print(f"[EVAL] Best model: {eval_report['best_model']}")
    for m_name, m_metrics in eval_report["models"].items():
        print(
            f"  - {m_name}: PR-AUC={m_metrics['pr_auc']:.4f}, "
            f"ROC-AUC={m_metrics['roc_auc']:.4f}, Recall={m_metrics['recall']:.4f}, "
            f"F1={m_metrics['f1_score']:.4f}"
        )

    best_name = eval_report["best_model"]
    best_model = models[best_name]
    shap_sample = X_test[FEATURE_COLUMNS].sample(min(300, len(X_test)), random_state=42)
    shap_info = generate_global_shap_summary(best_model, fe, shap_sample, model_name=best_name)
    print(f"[SHAP] Summary saved to {shap_info['summary_path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intelligent Credit Risk Prediction Pipeline")
    parser.add_argument("--n-iter", type=int, default=6)
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args()
    run_pipeline(n_iter=args.n_iter, cv_splits=args.cv_splits, use_smote=not args.no_smote)