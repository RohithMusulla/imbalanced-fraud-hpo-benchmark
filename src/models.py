"""Model definitions including scikit-learn, GBDT, and a scikit-learn-compatible PyTorch MLP."""

from typing import Dict

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb


class _MLPNet(nn.Module):
    """Feed-forward neural network with BatchNorm and Dropout for tabular classification."""

    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...] = (128, 64), dropout: float = 0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Scikit-learn-compatible PyTorch MLP with cost-sensitive BCEWithLogitsLoss."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        epochs: int = 15,
        pos_weight: float = 1.0,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.pos_weight = pos_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)

        self.classes_ = np.array([0, 1])
        self.model_ = _MLPNet(
            input_dim=X_arr.shape[1],
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device_)

        dataset = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        pos_w = torch.tensor([self.pos_weight], dtype=torch.float32, device=self.device_)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        self.model_.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                xb, yb = xb.to(self.device_), yb.to(self.device_)
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        probs = []

        for start in range(0, len(X_arr), self.batch_size):
            xb = torch.from_numpy(X_arr[start : start + self.batch_size]).to(self.device_)
            logits = self.model_(xb)
            probs.append(torch.sigmoid(logits).cpu().numpy())

        pos_probs = np.concatenate(probs)
        return np.column_stack([1.0 - pos_probs, pos_probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def get_baseline_models(
    scale_pos_weight: float = 1.0,
    random_state: int = 42,
) -> Dict[str, BaseEstimator]:
    """Return the 5 benchmark classifiers configured for imbalanced classification."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if scale_pos_weight > 1.0 else None,
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            class_weight="balanced_subsample" if scale_pos_weight > 1.0 else None,
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=random_state,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            verbose=-1,
            n_jobs=-1,
            random_state=random_state,
        ),
        "PyTorchMLP": PyTorchMLPClassifier(
            hidden_dims=(128, 64),
            dropout=0.3,
            lr=1e-3,
            epochs=15,
            pos_weight=scale_pos_weight,
            random_state=random_state,
        ),
    }
