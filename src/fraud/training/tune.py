"""Step 3.6: hyperparameter tuning with Optuna.

    python -m fraud.training.tune --model lgbm --imbalance weights --trials 50

Objective = mean PR-AUC over the 5 time-series CV folds of the TRAIN period. After each
fold the trial reports its score; the MedianPruner stops trials that are clearly worse
than earlier ones at the same fold, which saves a lot of time.

Each trial is logged to MLflow as a nested run under one parent run. The study is
stored in optuna.db, so an interrupted run resumes where it stopped. The best parameters
are written to configs/best_params_<model>.json (tracked in Git).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import optuna

from fraud.data.load import PROJECT_ROOT
from fraud.training.cv import time_series_cv
from fraud.training.data import load_xy
from fraud.training.models import (
    RANDOM_STATE,
    Imbalance,
    ModelName,
    build_model_pipeline,
    pos_weight_for,
)
from fraud.training.tracking import setup_mlflow

CONFIG_DIR = PROJECT_ROOT / "configs"
STORAGE = f"sqlite:///{(PROJECT_ROOT / 'optuna.db').as_posix()}"


def suggest_params(trial: optuna.Trial, model: ModelName) -> dict:
    if model == "lgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 500, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if model == "xgb":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    raise ValueError(f"No search space for {model!r}")


def best_params_path(model: str) -> Path:
    return CONFIG_DIR / f"best_params_{model}.json"


def tune(
    model: ModelName,
    imbalance: Imbalance,
    n_trials: int,
    drop: tuple[str, ...] = (),
) -> optuna.Study:
    X, y = load_xy("train")
    pos_weight = pos_weight_for(y)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, model)
        pipe = build_model_pipeline(model, imbalance, params, pos_weight, drop)
        with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
            mlflow.log_params(params)

            def report(i: int, score: float) -> None:
                mlflow.log_metric("cv_pr_auc_fold", score, step=i)
                trial.report(score, i)
                if trial.should_prune():
                    mlflow.set_tag("state", "pruned")
                    raise optuna.TrialPruned()

            scores = time_series_cv(pipe, X, y, on_fold=report)
            mlflow.set_tag("state", "complete")
            mlflow.log_metrics({"cv_pr_auc_mean": scores.mean(), "cv_pr_auc_std": scores.std()})
        return float(scores.mean())

    study = optuna.create_study(
        study_name=f"{model}-{imbalance}" + ("-drop-" + "-".join(drop) if drop else ""),
        storage=STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    remaining = n_trials - len(study.trials)
    with mlflow.start_run(run_name=f"optuna-{study.study_name}"):
        mlflow.set_tags({"step": "3.6-tuning", "model": model, "imbalance": imbalance})
        if remaining > 0:
            study.optimize(objective, n_trials=remaining)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_cv_pr_auc", study.best_value)

    CONFIG_DIR.mkdir(exist_ok=True)
    full_params = {**study.best_params, **({"subsample_freq": 1} if model == "lgbm" else {})}
    record = {
        "model": model,
        "imbalance": imbalance,
        "drop": list(drop),
        "params": full_params,
        "cv_pr_auc_mean": study.best_value,
        "trials": len(study.trials),
    }
    best_params_path(model).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description="Optuna tuning (train-period CV only)")
    parser.add_argument("--model", default="lgbm", choices=["lgbm", "xgb"])
    parser.add_argument("--imbalance", default="weights")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--drop", nargs="*", default=[])
    args = parser.parse_args()

    setup_mlflow()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = tune(args.model, args.imbalance, args.trials, tuple(args.drop))
    states = [t.state.name for t in study.trials]
    print(
        f"Trials: {len(states)} | complete {states.count('COMPLETE')} | "
        f"pruned {states.count('PRUNED')}"
    )
    print(f"Best CV PR-AUC: {study.best_value:.4f}")
    print("Best params:", json.dumps(study.best_params, indent=2))
    print(f"Saved -> {best_params_path(args.model)}")


if __name__ == "__main__":
    main()
