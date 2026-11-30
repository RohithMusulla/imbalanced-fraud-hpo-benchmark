"""Leak-free 5-fold Stratified CV pipeline with in-fold scaling, SMOTE, and PR-AUC/F1 metrics."""

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler


def find_best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[float, float]:
    """Find the probability threshold that maximizes F1-score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.clip(
        precisions[:-1] + recalls[:-1], a_min=1e-12, a_max=None
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def build_fold_pipeline(
    estimator: BaseEstimator,
    use_smote: bool = False,
    smote_sampling_strategy: float = 0.2,
    random_state: int = 42,
) -> ImbPipeline:
    """Build a single-fold pipeline where scaling and SMOTE fit ONLY on training data."""
    steps = [("scaler", RobustScaler())]
    if use_smote:
        steps.append(
            (
                "smote",
                SMOTE(
                    sampling_strategy=smote_sampling_strategy,
                    random_state=random_state,
                ),
            )
        )
    steps.append(("model", clone(estimator)))
    return ImbPipeline(steps=steps)


def evaluate_model_cv(
    estimator: BaseEstimator,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    n_splits: int = 5,
    use_smote: bool = False,
    smote_sampling_strategy: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run leak-free Stratified K-Fold CV and return fold-level + OOF metrics."""
    X_arr = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
    y_arr = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros(len(y_arr), dtype=np.float64)

    fold_pr_aucs = []
    fold_roc_aucs = []
    fold_f1s = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_arr, y_arr)):
        X_train, X_val = X_arr[train_idx], X_arr[val_idx]
        y_train, y_val = y_arr[train_idx], y_arr[val_idx]

        pipe = build_fold_pipeline(
            estimator=estimator,
            use_smote=use_smote,
            smote_sampling_strategy=smote_sampling_strategy,
            random_state=random_state + fold_idx,
        )
        pipe.fit(X_train, y_train)

        val_proba = pipe.predict_proba(X_val)[:, 1]
        oof_proba[val_idx] = val_proba

        pr_auc = average_precision_score(y_val, val_proba)
        roc_auc = roc_auc_score(y_val, val_proba)
        _, best_f1 = find_best_f1_threshold(y_val, val_proba)

        fold_pr_aucs.append(float(pr_auc))
        fold_roc_aucs.append(float(roc_auc))
        fold_f1s.append(float(best_f1))

    oof_pr_auc = float(average_precision_score(y_arr, oof_proba))
    oof_roc_auc = float(roc_auc_score(y_arr, oof_proba))
    best_thresh, oof_best_f1 = find_best_f1_threshold(y_arr, oof_proba)
    oof_f1_default = float(f1_score(y_arr, (oof_proba >= 0.5).astype(np.int64)))

    return {
        "mean_pr_auc": round(float(np.mean(fold_pr_aucs)), 4),
        "std_pr_auc": round(float(np.std(fold_pr_aucs)), 4),
        "mean_roc_auc": round(float(np.mean(fold_roc_aucs)), 4),
        "mean_best_f1": round(float(np.mean(fold_f1s)), 4),
        "oof_pr_auc": round(oof_pr_auc, 4),
        "oof_roc_auc": round(oof_roc_auc, 4),
        "oof_best_f1": round(oof_best_f1, 4),
        "oof_best_threshold": round(best_thresh, 4),
        "oof_f1_at_0_5": round(oof_f1_default, 4),
        "fold_pr_aucs": [round(x, 4) for x in fold_pr_aucs],
        "oof_proba": oof_proba,
    }
