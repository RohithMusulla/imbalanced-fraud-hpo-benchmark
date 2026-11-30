"""Bayesian HPO (Optuna TPE) vs. Random Search benchmark for imbalanced classification."""

from typing import Any, Dict

import lightgbm as lgb
import optuna
import pandas as pd
from optuna.samplers import RandomSampler, TPESampler

from src.pipeline import evaluate_model_cv

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest_lgbm_params(trial: optuna.Trial, random_state: int = 42) -> Dict[str, Any]:
    """Define the LightGBM hyperparameter search space."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 700),
        "learning_rate": trial.suggest_float("learning_rate", 1e-2, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 50.0, log=True),
        "verbose": -1,
        "n_jobs": -1,
        "random_state": random_state,
    }


def run_hpo_study(
    X: pd.DataFrame,
    y: pd.Series,
    sampler_type: str = "tpe",
    n_trials: int = 30,
    n_splits: int = 5,
    use_smote: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Run an Optuna HPO study using either Bayesian TPE or Random Search."""
    if sampler_type == "tpe":
        sampler = TPESampler(seed=random_state)
    elif sampler_type == "random":
        sampler = RandomSampler(seed=random_state)
    else:
        raise ValueError("sampler_type must be either 'tpe' or 'random'.")

    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_lgbm_params(trial, random_state=random_state)
        model = lgb.LGBMClassifier(**params)
        metrics = evaluate_model_cv(
            estimator=model,
            X=X,
            y=y,
            n_splits=n_splits,
            use_smote=use_smote,
            random_state=random_state,
        )
        trial.set_user_attr("oof_best_f1", metrics["oof_best_f1"])
        trial.set_user_attr("oof_roc_auc", metrics["oof_roc_auc"])
        return metrics["mean_pr_auc"]

    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    history = [
        {
            "trial": t.number,
            "mean_pr_auc": round(float(t.value), 4),
            "oof_best_f1": t.user_attrs.get("oof_best_f1"),
            "oof_roc_auc": t.user_attrs.get("oof_roc_auc"),
        }
        for t in study.trials
        if t.value is not None
    ]

    best_trial = study.best_trial
    return {
        "sampler": sampler_type,
        "n_trials": n_trials,
        "best_mean_pr_auc": round(float(best_trial.value), 4),
        "best_oof_f1": best_trial.user_attrs.get("oof_best_f1"),
        "best_params": best_trial.params,
        "history": history,
    }


def benchmark_tpe_vs_random(
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int = 30,
    n_splits: int = 5,
    use_smote: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Compare Optuna Bayesian HPO (TPE) against Random Search under identical budgets."""
    random_res = run_hpo_study(
        X=X,
        y=y,
        sampler_type="random",
        n_trials=n_trials,
        n_splits=n_splits,
        use_smote=use_smote,
        random_state=random_state,
    )
    tpe_res = run_hpo_study(
        X=X,
        y=y,
        sampler_type="tpe",
        n_trials=n_trials,
        n_splits=n_splits,
        use_smote=use_smote,
        random_state=random_state,
    )

    improvement = round(tpe_res["best_mean_pr_auc"] - random_res["best_mean_pr_auc"], 4)
    return {
        "random_search": random_res,
        "bayesian_tpe": tpe_res,
        "pr_auc_gain_tpe_over_random": improvement,
    }
