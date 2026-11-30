"""Data loading and validation utilities for the Credit Card Fraud dataset."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd


DEFAULT_LOCAL_PATH = Path("data/raw/creditcard.csv")
DEFAULT_KAGGLE_PATH = Path("/kaggle/input/creditcardfraud/creditcard.csv")


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve dataset path across local VS Code and Kaggle environments."""
    if data_path is not None:
        path = Path(data_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Dataset not found at provided path: {path}")

    for candidate in (DEFAULT_LOCAL_PATH, DEFAULT_KAGGLE_PATH):
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "creditcard.csv not found. Place it in 'data/raw/creditcard.csv' "
        "or attach the 'mlg-ulb/creditcardfraud' dataset on Kaggle."
    )


def load_fraud_data(
    data_path: str | Path | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the Credit Card Fraud dataset and return features (X) and target (y).

    Note: Feature scaling (RobustScaler/StandardScaler) is intentionally NOT
    applied here so that scaling happens strictly inside each CV fold to
    prevent data leakage.
    """
    path = resolve_data_path(data_path)
    df = pd.read_csv(path)

    if "Class" not in df.columns:
        raise ValueError("Expected target column 'Class' in dataset.")

    X = df.drop(columns=["Class"])
    y = df["Class"].astype(np.int64)

    return X, y


def summarize_imbalance(y: pd.Series) -> dict:
    """Return class counts and positive-class ratio."""
    total = int(len(y))
    positives = int(y.sum())
    negatives = total - positives
    pos_rate = (positives / total) * 100.0 if total > 0 else 0.0

    return {
        "total_samples": total,
        "negative_class": negatives,
        "positive_class": positives,
        "positive_rate_pct": round(pos_rate, 4),
    }
