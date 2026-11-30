"""Unit tests verifying leak-free CV execution, SMOTE integration, and PyTorch MLP compatibility."""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from src.data_loader import summarize_imbalance
from src.models import PyTorchMLPClassifier
from src.pipeline import evaluate_model_cv


def _make_imbalanced_data(n_samples: int = 400):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=6,
        weights=[0.95, 0.05],
        random_state=42,
    )
    return pd.DataFrame(X, columns=[f"V{i}" for i in range(10)]), pd.Series(y, name="Class")


def test_summarize_imbalance():
    _, y = _make_imbalanced_data(200)
    summary = summarize_imbalance(y)
    assert summary["total_samples"] == 200
    assert summary["negative_class"] + summary["positive_class"] == 200
    assert 0.0 < summary["positive_rate_pct"] < 15.0


def test_cv_pipeline_with_in_fold_smote():
    X, y = _make_imbalanced_data(400)
    model = LogisticRegression(max_iter=500, random_state=42)
    res = evaluate_model_cv(
        estimator=model,
        X=X,
        y=y,
        n_splits=3,
        use_smote=True,
        smote_sampling_strategy=0.3,
        random_state=42,
    )
    assert len(res["oof_proba"]) == len(y)
    assert np.all((res["oof_proba"] >= 0.0) & (res["oof_proba"] <= 1.0))
    assert 0.0 <= res["mean_pr_auc"] <= 1.0
    assert 0.0 <= res["oof_best_f1"] <= 1.0


def test_pytorch_mlp_in_cv_pipeline():
    X, y = _make_imbalanced_data(300)
    mlp = PyTorchMLPClassifier(hidden_dims=(32, 16), epochs=2, batch_size=64, random_state=42)
    res = evaluate_model_cv(
        estimator=mlp,
        X=X,
        y=y,
        n_splits=2,
        use_smote=False,
        random_state=42,
    )
    assert len(res["oof_proba"]) == len(y)
    assert np.all((res["oof_proba"] >= 0.0) & (res["oof_proba"] <= 1.0))
