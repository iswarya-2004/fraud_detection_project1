"""Steps 3.4 and 2.5: cross-validated experiments on the TRAIN period only.

    python -m fraud.training.experiments imbalance --model lgbm
    python -m fraud.training.experiments features  --model lgbm --imbalance weights

Imbalance (3.4): compare no handling vs class weights vs SMOTE vs undersampling.
Resampling sits inside the pipeline, so it touches training folds only. Resampling the
whole dataset *before* splitting would leak synthetic copies of validation frauds into
training and inflate scores.

Feature selection (2.5): correlation, model importance and SHAP flag weak features;
a CV ablation then checks whether dropping them actually loses PR-AUC.
"""

from __future__ import annotations

import argparse

import mlflow
import numpy as np
import pandas as pd

from fraud.explain.shap_utils import global_importance, model_input, tree_shap
from fraud.training.cv import N_SPLITS, time_series_cv
from fraud.training.data import load_xy
from fraud.training.models import (
    RANDOM_STATE,
    Imbalance,
    ModelName,
    build_model_pipeline,
    pos_weight_for,
)
from fraud.training.tracking import setup_mlflow

IMBALANCE_OPTIONS: tuple[Imbalance, ...] = ("none", "weights", "smote", "undersample")
# A feature set "loses nothing" if mean CV PR-AUC drops by less than this.
ABLATION_TOLERANCE = 0.002
# Flag features with less than this share of total mean |SHAP|.
SHAP_SHARE_THRESHOLD = 0.01


def cv_run(
    run_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    model: ModelName,
    imbalance: Imbalance,
    drop: tuple[str, ...] = (),
    tags: dict | None = None,
) -> np.ndarray:
    pipe = build_model_pipeline(model, imbalance, pos_weight=pos_weight_for(y), drop=drop)
    with mlflow.start_run(run_name=run_name):
        mlflow.set_tags(
            {"model": model, "imbalance": imbalance, "dropped": ",".join(drop), **(tags or {})}
        )
        scores = time_series_cv(pipe, X, y)
        mlflow.log_metrics(
            {
                "cv_pr_auc_mean": scores.mean(),
                "cv_pr_auc_std": scores.std(),
                **{f"cv_pr_auc_fold{i}": s for i, s in enumerate(scores)},
            }
        )
    print(f"  {run_name:<40} PR-AUC {scores.mean():.4f} ± {scores.std():.4f}", flush=True)
    return scores


def imbalance_experiment(X: pd.DataFrame, y: pd.Series, model: ModelName) -> pd.DataFrame:
    rows = {}
    for imb in IMBALANCE_OPTIONS:
        scores = cv_run(f"cv-{model}-{imb}", X, y, model, imb, tags={"step": "3.4-imbalance"})
        rows[imb] = {"cv_pr_auc_mean": scores.mean(), "cv_pr_auc_std": scores.std()}
        rows[imb].update({f"fold{i}": s for i, s in enumerate(scores)})
    return pd.DataFrame(rows).T.sort_values("cv_pr_auc_mean", ascending=False)


def feature_diagnostics(
    X: pd.DataFrame, y: pd.Series, model: ModelName, imbalance: Imbalance
) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    """Fit once on train; return importance table and highly correlated feature pairs."""
    pipe = build_model_pipeline(model, imbalance, pos_weight=pos_weight_for(y))
    pipe.fit(X, y)
    est = pipe.steps[-1][1]

    sample = X.sample(n=min(20_000, len(X)), random_state=RANDOM_STATE)
    shap_share = global_importance(tree_shap(pipe, sample))
    features = model_input(pipe, sample)
    importance = pd.Series(est.feature_importances_, index=features.columns)
    table = pd.DataFrame(
        {
            "model_importance_share": importance / importance.sum(),
            "shap_share": shap_share,
        }
    ).sort_values("shap_share", ascending=False)

    corr = features.corr(method="spearman").abs()
    pairs = [
        (a, b, float(corr.loc[a, b]))
        for i, a in enumerate(corr.columns)
        for b in corr.columns[i + 1 :]
        if corr.loc[a, b] > 0.9
    ]
    return table, pairs


def feature_selection(
    X: pd.DataFrame,
    y: pd.Series,
    model: ModelName,
    imbalance: Imbalance,
    candidates: tuple[str, ...] = (),
) -> None:
    """`candidates`: extra features to ablate besides the SHAP-weak ones (e.g. features
    that showed no univariate signal in docs/features.md, or one of a correlated pair)."""
    table, pairs = feature_diagnostics(X, y, model, imbalance)
    print("\nImportance on TRAIN (shares of total):")
    print(table.round(4).to_string())
    print("\nFeature pairs with |Spearman r| > 0.9:", pairs or "none")

    weak = tuple(table.index[table["shap_share"] < SHAP_SHARE_THRESHOLD])
    print(f"\nWeak features (SHAP share < {SHAP_SHARE_THRESHOLD:.0%}): {list(weak) or 'none'}")
    weak = weak + tuple(c for c in candidates if c not in weak)
    print(f"Ablation candidates: {list(weak)}")

    print(f"\nAblation ({N_SPLITS}-fold time-series CV):")
    tags = {"step": "2.5-feature-selection"}
    base = cv_run(f"fs-{model}-all-features", X, y, model, imbalance, tags=tags)
    results = {"(all features)": base.mean()}
    for feat in weak:
        results[f"drop {feat}"] = cv_run(
            f"fs-{model}-drop-{feat}", X, y, model, imbalance, (feat,), tags
        ).mean()
    if len(weak) > 1:
        results["drop all candidates"] = cv_run(
            f"fs-{model}-drop-candidates", X, y, model, imbalance, weak, tags
        ).mean()

    summary = pd.Series(results, name="cv_pr_auc_mean").to_frame()
    summary["change_vs_all"] = summary["cv_pr_auc_mean"] - base.mean()
    summary["loses_nothing"] = summary["change_vs_all"] > -ABLATION_TOLERANCE
    print("\n" + summary.round(4).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validated experiments (train only)")
    parser.add_argument("experiment", choices=["imbalance", "features"])
    parser.add_argument("--model", default="lgbm", choices=["rf", "xgb", "lgbm"])
    parser.add_argument("--imbalance", default="weights", choices=IMBALANCE_OPTIONS)
    parser.add_argument("--candidates", nargs="*", default=[], help="extra features to ablate")
    args = parser.parse_args()

    setup_mlflow()
    X, y = load_xy("train")
    if args.experiment == "imbalance":
        print(f"Imbalance strategies for {args.model} ({N_SPLITS}-fold time-series CV):")
        table = imbalance_experiment(X, y, args.model)
        print("\n" + table.round(4).to_string())
    else:
        feature_selection(X, y, args.model, args.imbalance, tuple(args.candidates))


if __name__ == "__main__":
    main()
