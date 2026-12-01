"""Steps 3.7-3.9: final evaluation, explanations and registration.

    python -m fraud.training.evaluate --model lgbm --fp-cost 10

1. Fit the tuned pipeline (configs/best_params_<model>.json) on TRAIN.
2. VALID: PR curve, calibration, cost curve, and the cost-based THRESHOLD.
3. TEST:  scored exactly once, with the threshold fixed on valid.
4. SHAP:  global importance and local explanations (valid sample).
5. Log everything to MLflow, register the pipeline, set the `champion` alias.

`--fp-cost` (cost of one false alarm, in $) is an ASSUMPTION: the business has not
provided it yet (docs/problem.md, assumption A5). A sensitivity table shows how the
threshold moves for other values.
"""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay

from fraud.data.load import PROJECT_ROOT
from fraud.data.validate import TIME_COL
from fraud.explain.shap_utils import global_importance, top_reasons, tree_shap
from fraud.training.data import load_xy
from fraud.training.metrics import (
    best_cost_threshold,
    cost_at_threshold,
    cost_curve,
    score_metrics,
    threshold_metrics,
)
from fraud.training.models import RANDOM_STATE, build_model_pipeline, pos_weight_for
from fraud.training.register import log_and_register
from fraud.training.tracking import setup_mlflow
from fraud.training.tune import best_params_path

FIG_DIR = PROJECT_ROOT / "docs" / "figures"
REPORT_PATH = PROJECT_ROOT / "reports" / "final_metrics.json"
FP_COST_SENSITIVITY = (2.0, 5.0, 10.0, 25.0, 50.0)


def _save(fig: plt.Figure, name: str) -> None:
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    mlflow.log_artifact(str(path), artifact_path="figures")


def plot_pr_and_calibration(y_valid, p_valid, threshold: float, chosen: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    PrecisionRecallDisplay.from_predictions(y_valid, p_valid, ax=axes[0], name="model")
    axes[0].axhline(y_valid.mean(), ls="--", color="grey", label="random (fraud rate)")
    axes[0].scatter(
        chosen["recall"],
        chosen["precision"],
        color="#C44E52",
        zorder=5,
        label=f"chosen threshold {threshold:.3f}",
    )
    axes[0].set_title("Precision-Recall curve (valid)")
    axes[0].legend(loc="lower left")
    CalibrationDisplay.from_predictions(
        y_valid, p_valid, n_bins=10, strategy="uniform", ax=axes[1], name="model"
    )
    axes[1].set_title("Calibration (valid, equal-width bins)")
    _save(fig, "model_pr_calibration.png")


def plot_cost_and_confusion(y_valid, p_valid, amt, fp_cost: float, threshold: float) -> None:
    thresholds, costs = cost_curve(y_valid, p_valid, amt, fp_cost)
    finite = np.isfinite(thresholds)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(thresholds[finite], costs[finite] / 1000)
    axes[0].axvline(threshold, color="#C44E52", ls="--", label=f"min cost @ {threshold:.3f}")
    axes[0].set(
        xscale="log",
        xlabel="threshold (log)",
        ylabel="expected cost ($k)",
        title=f"Cost curve (valid, FP cost = ${fp_cost:g})",
    )
    axes[0].legend()
    ConfusionMatrixDisplay.from_predictions(
        y_valid,
        (p_valid >= threshold).astype(int),
        display_labels=["legit", "fraud"],
        ax=axes[1],
        colorbar=False,
        values_format=",",
    )
    axes[1].set_title(f"Confusion matrix (valid, threshold {threshold:.3f})")
    _save(fig, "model_cost_confusion.png")


def plot_shap(explanation: shap.Explanation, p_sample, y_sample) -> pd.DataFrame:
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title("SHAP: global feature impact (valid sample)")
    _save(plt.gcf(), "model_shap_beeswarm.png")

    # Local: the highest-scored true fraud in the sample.
    frauds = np.flatnonzero(np.asarray(y_sample) == 1)
    row = int(frauds[np.argmax(np.asarray(p_sample)[frauds])])
    plt.figure()
    shap.plots.waterfall(explanation[row], max_display=10, show=False)
    plt.title(f"Why one fraud scored {p_sample[row]:.3f}")
    _save(plt.gcf(), "model_shap_waterfall.png")
    return top_reasons(explanation, row)


def group_report(X: pd.DataFrame, y: pd.Series, p: np.ndarray, threshold: float) -> dict:
    """Recall / FPR / precision per gender and age band at the chosen threshold.

    Gender is never a model input; age is. Large gaps between groups would need review
    before deployment (fairness check promised in docs/features.md).
    """
    age = (X[TIME_COL] - X["dob"]).dt.days / 365.25
    groups = {
        "gender": X["gender"].astype(str),
        "age_band": pd.cut(age, [0, 25, 45, 65, 120], right=False).astype(str),
    }
    out: dict = {}
    for name, g in groups.items():
        out[name] = {}
        for value in sorted(g.unique()):
            mask = (g == value).to_numpy()
            m = threshold_metrics(y.to_numpy()[mask], p[mask], threshold)
            out[name][value] = {
                "n": int(mask.sum()),
                "fraud": int(y.to_numpy()[mask].sum()),
                "recall": m["recall"],
                "fpr": m["fpr"],
                "precision": m["precision"],
            }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Final evaluation + registration")
    parser.add_argument("--model", default="lgbm", choices=["lgbm", "xgb"])
    parser.add_argument("--fp-cost", type=float, default=10.0)
    parser.add_argument("--no-register", action="store_true")
    args = parser.parse_args()

    config = json.loads(best_params_path(args.model).read_text(encoding="utf-8"))
    setup_mlflow()
    X_train, y_train = load_xy("train")
    X_valid, y_valid = load_xy("valid")

    pipe = build_model_pipeline(
        args.model,
        config["imbalance"],
        config["params"],
        pos_weight_for(y_train),
        tuple(config["drop"]),
    )
    with mlflow.start_run(run_name=f"final-{args.model}"):
        mlflow.set_tags(
            {
                "step": "3.7-3.9-final",
                "model": args.model,
                "imbalance": config["imbalance"],
                "dropped": ",".join(config["drop"]),
            }
        )
        mlflow.log_params({**config["params"], "fp_cost_assumed": args.fp_cost})
        pipe.fit(X_train, y_train)

        # ---- VALID: all decisions are made here ------------------------------------
        p_valid = pipe.predict_proba(X_valid)[:, 1]
        valid_scores = score_metrics(y_valid, p_valid)
        threshold, valid_cost = best_cost_threshold(y_valid, p_valid, X_valid["amt"], args.fp_cost)
        valid_at_t = threshold_metrics(y_valid, p_valid, threshold)
        fairness = group_report(X_valid, y_valid, p_valid, threshold)
        sensitivity = {}
        for c in FP_COST_SENSITIVITY:
            t, cost = best_cost_threshold(y_valid, p_valid, X_valid["amt"], c)
            m = threshold_metrics(y_valid, p_valid, t)
            sensitivity[c] = {
                "threshold": t,
                "precision": m["precision"],
                "recall": m["recall"],
                "alerts": m["alerts"],
                "expected_cost": cost,
            }
        plot_pr_and_calibration(y_valid, p_valid, threshold, valid_at_t)
        plot_cost_and_confusion(y_valid, p_valid, X_valid["amt"], args.fp_cost, threshold)

        # ---- SHAP on a valid sample --------------------------------------------------
        sample = X_valid.sample(n=min(5000, len(X_valid)), random_state=RANDOM_STATE)
        explanation = tree_shap(pipe, sample)
        shap_global = global_importance(explanation)
        reasons = plot_shap(
            explanation, pipe.predict_proba(sample)[:, 1], y_valid.loc[sample.index]
        )

        # ---- TEST: touched once, threshold fixed from valid --------------------------
        X_test, y_test = load_xy("test")
        p_test = pipe.predict_proba(X_test)[:, 1]
        test_scores = score_metrics(y_test, p_test)
        test_at_t = threshold_metrics(y_test, p_test, threshold)
        test_cost = cost_at_threshold(y_test, p_test, X_test["amt"], args.fp_cost, threshold)

        mlflow.log_metrics(
            {
                **{f"val_{k}": v for k, v in valid_scores.items()},
                **{f"val_at_t_{k}": v for k, v in valid_at_t.items()},
                **{f"test_{k}": v for k, v in test_scores.items()},
                **{f"test_at_t_{k}": v for k, v in test_at_t.items()},
                "val_expected_cost": valid_cost,
                "test_expected_cost": test_cost,
            }
        )

        report = {
            "model": args.model,
            "imbalance": config["imbalance"],
            "dropped": config["drop"],
            "params": config["params"],
            "cv_pr_auc_mean": config["cv_pr_auc_mean"],
            "fp_cost_assumed": args.fp_cost,
            "threshold": threshold,
            "valid": {**valid_scores, "at_threshold": valid_at_t, "expected_cost": valid_cost},
            "test": {**test_scores, "at_threshold": test_at_t, "expected_cost": test_cost},
            "threshold_sensitivity_valid": {str(k): v for k, v in sensitivity.items()},
            "fairness_valid": fairness,
            "shap_global_share": shap_global.round(4).to_dict(),
            "example_top_reasons": reasons.round(4).to_dict(orient="records"),
            "baseline_no_model_cost": {
                "valid": float(X_valid["amt"][y_valid == 1].sum()),
                "test": float(X_test["amt"][y_test == 1].sum()),
            },
        }
        REPORT_PATH.parent.mkdir(exist_ok=True)
        REPORT_PATH.write_text(json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8")
        mlflow.log_artifact(str(REPORT_PATH))

        if not args.no_register:
            version = log_and_register(
                pipe,
                X_valid,
                threshold,
                tags={"fp_cost_assumed": str(args.fp_cost), "imbalance": config["imbalance"]},
            )
            report["registered_version"] = version
            REPORT_PATH.write_text(
                json.dumps(report, indent=2, default=float) + "\n", encoding="utf-8"
            )

    print(
        json.dumps({k: report[k] for k in ("threshold", "valid", "test")}, indent=2, default=float)
    )
    print("Registered version:", report.get("registered_version", "(not registered)"))


if __name__ == "__main__":
    main()
