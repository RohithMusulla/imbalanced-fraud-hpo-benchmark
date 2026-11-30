"""Master script to run the 5-model CV benchmark, SMOTE/weighting ablation, Optuna HPO, and SHAP plots."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.preprocessing import RobustScaler

from src.data_loader import load_fraud_data, summarize_imbalance
from src.explainability import (
    generate_shap_plots,
    plot_hpo_convergence,
    plot_pr_curves,
)
from src.hpo import benchmark_tpe_vs_random
from src.models import get_baseline_models
from src.pipeline import evaluate_model_cv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Imbalanced Classification & Bayesian HPO Benchmark"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Path to creditcard.csv (auto-detects local or Kaggle path if omitted).",
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Number of Stratified K-Fold splits (default: 5).",
    )
    parser.add_argument(
        "--hpo-trials",
        type=int,
        default=30,
        help="Number of trials per HPO sampler (TPE and Random Search).",
    )
    parser.add_argument(
        "--metrics-dir",
        type=str,
        default="reports/metrics",
        help="Directory to save JSON/CSV benchmark metrics.",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default="reports/figures",
        help="Directory to save plots.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Global random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_dir = Path(args.metrics_dir)
    figures_dir = Path(args.figures_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("1. Loading dataset...")
    X, y = load_fraud_data(args.data_path)
    summary = summarize_imbalance(y)
    print(f"   Dataset summary: {summary}")

    neg_count = summary["negative_class"]
    pos_count = summary["positive_class"]
    imbalance_ratio = neg_count / max(pos_count, 1)

    print("\n2. Running 5-model Stratified CV benchmark (cost-sensitive weighting)...")
    models = get_baseline_models(
        scale_pos_weight=imbalance_ratio,
        random_state=args.random_state,
    )

    benchmark_rows = []
    oof_probas = {}

    for name, estimator in models.items():
        print(f"   Evaluating {name}...")
        res = evaluate_model_cv(
            estimator=estimator,
            X=X,
            y=y,
            n_splits=args.n_splits,
            use_smote=False,
            random_state=args.random_state,
        )
        oof_probas[name] = res.pop("oof_proba")
        row = {"model": name, "strategy": "cost_sensitive", **res}
        benchmark_rows.append(row)
        print(
            f"   -> {name}: Mean PR-AUC={res['mean_pr_auc']:.4f} | "
            f"OOF Best F1={res['oof_best_f1']:.4f}"
        )

    print("\n3. Running imbalance-handling ablation study (LightGBM)...")
    ablation_configs = [
        ("none", False, 1.0),
        ("in_fold_smote", True, 1.0),
        ("cost_sensitive", False, imbalance_ratio),
    ]
    ablation_rows = []

    for label, use_smote, spw in ablation_configs:
        lgbm_ablation = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            verbose=-1,
            n_jobs=-1,
            random_state=args.random_state,
        )
        res = evaluate_model_cv(
            estimator=lgbm_ablation,
            X=X,
            y=y,
            n_splits=args.n_splits,
            use_smote=use_smote,
            random_state=args.random_state,
        )
        res.pop("oof_proba")
        ablation_rows.append({"strategy": label, **res})
        print(
            f"   -> Ablation [{label}]: Mean PR-AUC={res['mean_pr_auc']:.4f} | "
            f"OOF Best F1={res['oof_best_f1']:.4f}"
        )

    print(f"\n4. Running Optuna TPE vs. Random Search ({args.hpo_trials} trials each)...")
    hpo_results = benchmark_tpe_vs_random(
        X=X,
        y=y,
        n_trials=args.hpo_trials,
        n_splits=args.n_splits,
        use_smote=False,
        random_state=args.random_state,
    )
    print(
        f"   -> Random Search Best PR-AUC: {hpo_results['random_search']['best_mean_pr_auc']:.4f}"
    )
    print(
        f"   -> Bayesian TPE Best PR-AUC:  {hpo_results['bayesian_tpe']['best_mean_pr_auc']:.4f}"
    )

    print("\n5. Training best tuned LightGBM and generating SHAP + comparison plots...")
    best_params = {
        **hpo_results["bayesian_tpe"]["best_params"],
        "verbose": -1,
        "n_jobs": -1,
        "random_state": args.random_state,
    }
    scaler = RobustScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    best_model = lgb.LGBMClassifier(**best_params)
    best_model.fit(X_scaled, y)

    X_shap_sample = X_scaled.sample(n=min(2000, len(X_scaled)), random_state=args.random_state)
    shap_paths = generate_shap_plots(best_model, X_shap_sample, output_dir=figures_dir)
    pr_curve_path = plot_pr_curves(y.to_numpy(), oof_probas, output_dir=figures_dir)
    hpo_plot_path = plot_hpo_convergence(hpo_results, output_dir=figures_dir)

    pd.DataFrame(benchmark_rows).to_csv(metrics_dir / "model_benchmark.csv", index=False)
    pd.DataFrame(ablation_rows).to_csv(metrics_dir / "ablation_study.csv", index=False)

    full_report = {
        "dataset_summary": summary,
        "model_benchmark": benchmark_rows,
        "ablation_study": ablation_rows,
        "hpo_benchmark": hpo_results,
        "figures": {
            **shap_paths,
            "pr_curves": pr_curve_path,
            "hpo_convergence": hpo_plot_path,
        },
    }
    with open(metrics_dir / "benchmark_summary.json", "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print(f"\nDone! Metrics saved to '{metrics_dir}' and figures saved to '{figures_dir}'.")


if __name__ == "__main__":
    main()
