"""Steps 3.1-3.3: train models on TRAIN, score them on VALID, log every run to MLflow.

    python -m fraud.training.train                      # all models
    python -m fraud.training.train --models dummy logreg

Baselines first (step 3.2): the dummy model's PR-AUC equals the fraud rate (random
guessing); logistic regression shows what a simple, explainable model achieves. Every
later model must beat both.

The test split is NOT used here. It is touched once, in the final evaluation.
"""

from __future__ import annotations

import argparse
import time

import mlflow
import pandas as pd

from fraud.training.data import load_xy
from fraud.training.metrics import score_metrics
from fraud.training.models import Imbalance, ModelName, build_model_pipeline, pos_weight_for
from fraud.training.tracking import setup_mlflow

ALL_MODELS: tuple[ModelName, ...] = ("dummy", "logreg", "rf", "xgb", "lgbm")


def train_and_score(
    name: ModelName,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    imbalance: Imbalance = "weights",
    params: dict | None = None,
    run_name: str | None = None,
    tags: dict | None = None,
) -> dict[str, float]:
    """Fit one pipeline on train, score on valid, log the run. Returns valid metrics."""
    pipe = build_model_pipeline(name, imbalance, params, pos_weight=pos_weight_for(y_train))
    with mlflow.start_run(run_name=run_name or f"{name}-{imbalance}"):
        mlflow.set_tags({"model": name, "imbalance": imbalance, **(tags or {})})
        start = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        proba = pipe.predict_proba(X_valid)[:, 1]

        model_params = pipe.named_steps["model"].get_params()
        mlflow.log_params({k: v for k, v in model_params.items() if v is not None})
        metrics = {f"val_{k}": v for k, v in score_metrics(y_valid, proba).items()}
        metrics["fit_seconds"] = fit_seconds
        mlflow.log_metrics(metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(ALL_MODELS))
    args = parser.parse_args()

    setup_mlflow()
    X_train, y_train = load_xy("train")
    X_valid, y_valid = load_xy("valid")

    results = {}
    for name in args.models:
        step = "3.2-baseline" if name in ("dummy", "logreg") else "3.3-model"
        print(f"Training {name} ...", flush=True)
        results[name] = train_and_score(
            name, X_train, y_train, X_valid, y_valid, tags={"step": step}
        )

    table = pd.DataFrame(results).T.sort_values("val_pr_auc", ascending=False)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table.round(4))


if __name__ == "__main__":
    main()
