"""SHAP explainability, Precision-Recall curves, and HPO convergence plotting utilities."""

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, precision_recall_curve


def generate_shap_plots(
    model,
    X_sample: pd.DataFrame,
    output_dir: str | Path = "reports/figures",
    max_display: int = 15,
) -> Dict[str, str]:
    """Generate and save SHAP beeswarm summary and bar feature-importance plots."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        shap_vals = shap_values[1]
    elif getattr(shap_values, "ndim", 2) == 3:
        shap_vals = shap_values[:, :, 1]
    else:
        shap_vals = shap_values

    summary_path = out_path / "shap_summary.png"
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_sample, max_display=max_display, show=False)
    plt.title("SHAP Summary Plot (Top Fraud Drivers)", fontsize=12)
    plt.tight_layout()
    plt.savefig(summary_path, dpi=200, bbox_inches="tight")
    plt.close()

    bar_path = out_path / "shap_feature_importance.png"
    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_vals, X_sample, plot_type="bar", max_display=max_display, show=False
    )
    plt.title("Mean |SHAP Value| Feature Importance", fontsize=12)
    plt.tight_layout()
    plt.savefig(bar_path, dpi=200, bbox_inches="tight")
    plt.close()

    return {
        "shap_summary": str(summary_path),
        "shap_feature_importance": str(bar_path),
    }


def plot_pr_curves(
    y_true: np.ndarray,
    model_probas: Dict[str, np.ndarray],
    output_dir: str | Path = "reports/figures",
) -> str:
    """Plot and save out-of-fold Precision-Recall curves for all benchmarked models."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_path = out_path / "pr_curves_comparison.png"

    plt.figure(figsize=(9, 6))
    baseline_rate = float(np.mean(y_true))
    plt.axhline(
        y=baseline_rate,
        color="gray",
        linestyle="--",
        linewidth=1,
        label=f"No-Skill Baseline (AP = {baseline_rate:.4f})",
    )

    for name, proba in model_probas.items():
        precision, recall, _ = precision_recall_curve(y_true, proba)
        ap = average_precision_score(y_true, proba)
        plt.plot(recall, precision, linewidth=2, label=f"{name} (PR-AUC = {ap:.4f})")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("5-Fold Out-of-Fold Precision-Recall Curves")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

    return str(save_path)


def plot_hpo_convergence(
    hpo_results: Dict,
    output_dir: str | Path = "reports/figures",
) -> str:
    """Plot best-so-far PR-AUC across trials for Bayesian TPE vs. Random Search."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    save_path = out_path / "hpo_tpe_vs_random.png"

    def _best_so_far(history):
        scores = [entry["mean_pr_auc"] for entry in history]
        return np.maximum.accumulate(scores)

    tpe_curve = _best_so_far(hpo_results["bayesian_tpe"]["history"])
    rand_curve = _best_so_far(hpo_results["random_search"]["history"])

    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(tpe_curve) + 1), tpe_curve, marker="o", label="Optuna Bayesian (TPE)")
    plt.plot(range(1, len(rand_curve) + 1), rand_curve, marker="s", linestyle="--", label="Random Search")
    plt.xlabel("Trial Number")
    plt.ylabel("Best 5-Fold Mean PR-AUC")
    plt.title("Hyperparameter Optimization Convergence: Bayesian TPE vs. Random Search")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

    return str(save_path)
