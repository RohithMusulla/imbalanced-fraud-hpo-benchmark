# Imbalanced Fraud Classification & Bayesian HPO Benchmark

A leak-free, modular machine learning benchmark on the **Credit Card Fraud Detection** dataset (`284,807` transactions, `492` fraudulent cases, `0.1727%` positive class rate), comparing five classifier families, imbalance-handling strategies, Optuna **TPE vs. Random Search** hyperparameter optimization, and **SHAP** explainability.

## Repository Structure

```text
imbalanced-fraud-hpo-benchmark/
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Dataset path resolution, loading, and class-imbalance summary
│   ├── models.py           # LogisticRegression, RandomForest, XGBoost, LightGBM, PyTorchMLP
│   ├── pipeline.py         # Leak-free Stratified K-Fold CV, in-fold RobustScaler/SMOTE, best-F1 threshold
│   ├── hpo.py              # Optuna TPE vs. Random Search benchmark for LightGBM
│   ├── explainability.py   # SHAP summary/bar plots, OOF PR curves, and HPO convergence plots
│   └── run_benchmark.py    # End-to-end CLI runner exporting CSVs, JSON summary, and figures
└── tests/
    └── test_pipeline.py    # Unit tests for imbalance summary, SMOTE CV, and PyTorch MLP
```

## 5-Fold Stratified CV Benchmark (Cost-Sensitive Weighting)

| Model | Mean PR-AUC | OOF Best F1 |
| :--- | :---: | :---: |
| **XGBoost** | **0.8627** | **0.8719** |
| **RandomForest** | 0.8477 | 0.8528 |
| **PyTorchMLP** | 0.7437 | 0.7951 |
| **LogisticRegression** | 0.7292 | 0.8097 |
| **LightGBM** | 0.0371 | 0.0249 |

## Imbalance-Handling Ablation (LightGBM, 5-Fold CV)

| Strategy | Mean PR-AUC | OOF Best F1 |
| :--- | :---: | :---: |
| **In-Fold SMOTE** | **0.8595** | **0.8757** |
| **None (Unweighted)** | 0.6099 | 0.6037 |
| **Cost-Sensitive (`scale_pos_weight`)** | 0.0386 | 0.0652 |

## Hyperparameter Optimization: Optuna TPE vs. Random Search (15 Trials)

* **Random Search Best Mean PR-AUC:** `0.8543`
* **Bayesian TPE Best Mean PR-AUC:** **`0.8579`** (`+0.0036` over Random Search; recovers LightGBM from `0.0371` baseline)

## Generated Artifacts

* `reports/metrics/model_benchmark.csv`
* `reports/metrics/ablation_study.csv`
* `reports/metrics/benchmark_summary.json`
* `reports/figures/pr_curves_comparison.png`
* `reports/figures/hpo_tpe_vs_random.png`
* `reports/figures/shap_summary.png`
* `reports/figures/shap_feature_importance.png`

## Running Tests & Benchmark

```bash
python -m pytest -v
python -m src.run_benchmark --n-splits 5 --hpo-trials 15
```