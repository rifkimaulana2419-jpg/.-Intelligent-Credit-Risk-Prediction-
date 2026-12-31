from __future__ import annotations

import json
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from config import (
    BEST_MODEL_META_FILE,
    FEATURE_ENGINEER_FILE,
    MODEL_FILES,
    PREPROCESSOR_FILE,
    RANDOM_STATE,
)
from src.feature_engineering import CreditFeatureEngineer
from src.preprocessing import build_preprocessor


def _build_models(scale_pos_weight: float) -> Dict[str, Tuple[Any, Dict[str, list]]]:
    """Mendefinisikan estimator dan ruang hyperparameter tuning."""
    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    lr_params = {
        "clf__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
        "clf__solver": ["lbfgs"],
    }

    rf = RandomForestClassifier(
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    rf_params = {
        "clf__n_estimators": [150, 250, 400],
        "clf__max_depth": [6, 10, 16, None],
        "clf__min_samples_split": [2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
    }

    xgb = XGBClassifier(
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    xgb_params = {
        "clf__n_estimators": [150, 250, 400],
        "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.02, 0.05, 0.1],
        "clf__subsample": [0.75, 0.9, 1.0],
        "clf__colsample_bytree": [0.75, 0.9, 1.0],
    }

    return {
        "Logistic Regression": (lr, lr_params),
        "Random Forest": (rf, rf_params),
        "XGBoost": (xgb, xgb_params),
    }


def train_all_models(
    X_train_raw: pd.DataFrame,
    y_train: pd.Series,
    use_smote: bool = True,
    n_iter: int = 8,
    cv_splits: int = 3,
) -> Dict[str, Any]:
    """Melatih LR, Random Forest, dan XGBoost dengan anti-leakage CV & SMOTE."""
    fe = CreditFeatureEngineer()
    X_train_fe = fe.fit_transform(X_train_raw)
    preprocessor = build_preprocessor(X_train_fe)

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    models_spec = _build_models(scale_pos_weight=scale_pos_weight)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    trained_pipelines: Dict[str, Any] = {}
    tuning_summary: Dict[str, Any] = {}

    for name, (estimator, param_dist) in models_spec.items():
        steps = [("prep", preprocessor)]
        if use_smote:
            steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        steps.append(("clf", estimator))

        pipeline = ImbPipeline(steps=steps)
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_dist,
            n_iter=min(n_iter, int(np.prod([len(v) for v in param_dist.values()]))),
            scoring="average_precision",
            cv=cv,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        search.fit(X_train_fe, y_train)

        best_pipe = search.best_estimator_
        trained_pipelines[name] = best_pipe
        tuning_summary[name] = {
            "best_cv_pr_auc": float(search.best_score_),
            "best_params": search.best_params_,
        }

        joblib.dump(best_pipe, MODEL_FILES[name])

    joblib.dump(fe, FEATURE_ENGINEER_FILE)

    # Simpan preprocessor terpisah yang sudah di-fit untuk referensi inspeksi
    fitted_prep = trained_pipelines["XGBoost"].named_steps["prep"]
    joblib.dump(fitted_prep, PREPROCESSOR_FILE)

    with open(BEST_MODEL_META_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "use_smote": use_smote,
                "cv_splits": cv_splits,
                "tuning_summary": tuning_summary,
            },
            f,
            indent=2,
        )

    return trained_pipelines