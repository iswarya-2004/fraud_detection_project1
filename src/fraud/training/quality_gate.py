"""Step 7.2: model quality gate. Fails the CI build if the model recipe got worse.

    python -m fraud.training.quality_gate                       # check (exit 1 = regression)
    python -m fraud.training.quality_gate --update-reference    # accept new numbers (review!)
    python -m fraud.training.quality_gate --register-uri http://127.0.0.1:5000

What it protects: every pull request can change cleaning, features, the pipeline or the
hyper-parameters. Unit tests check that code *runs*; only retraining shows whether the
model is still as *good*. Retraining on all 1.3M training rows on every pull request
would be slow, so the gate trains on a FIXED SAMPLE:

- the same raw files (SHA-256 verified),
- a fixed set of cards (~25%, chosen by a hash of the card number) with ALL their
  transactions, so the per-card history features are exactly what full training sees,
- the same time-based split rule, the same recipe (configs/best_params_lgbm.json).

It scores the VALIDATION part of that sample. The test split is never touched: test is
scored once, at final evaluation (Phase 3), never in a loop of pull requests.

The PR-AUC must stay within `tolerance` of the reference in configs/quality_gate.json.
The tolerance absorbs tiny numeric differences between machines (Windows laptop vs Linux
CI runner); a real regression is far bigger. When a change is *meant* to move the
numbers, run with --update-reference and commit the new file: the change is then visible
and reviewed in the pull request.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

from fraud.data.load import PROJECT_ROOT, RAW_DIR, load_raw
from fraud.data.split import time_split
from fraud.data.validate import LABEL_COL
from fraud.features.make_dataset import build_from_splits
from fraud.training.metrics import best_cost_threshold, score_metrics, threshold_metrics
from fraud.training.models import build_model_pipeline

CONFIG_PATH = PROJECT_ROOT / "configs" / "quality_gate.json"
RECIPE_PATH = PROJECT_ROOT / "configs" / "best_params_lgbm.json"
FP_COST = 10.0  # same assumed false-alarm cost as Phase 3 (an ASSUMPTION, see model card)

# Reproducibility across machines: a fixed thread count and LightGBM's deterministic mode.
DETERMINISM = {"deterministic": True, "force_col_wise": True, "n_jobs": 4}


def card_in_sample(cc_num: pd.Series, share_pct: int) -> pd.Series:
    """True for a fixed ~share_pct% of cards, the same on every machine and every run.

    Uses MD5 of the card number (Python's own hash() changes between processes).
    """
    cards = pd.Series(cc_num.unique())
    bucket = cards.map(lambda c: int(hashlib.md5(str(c).encode()).hexdigest()[:8], 16) % 100)
    chosen = set(cards[bucket < share_pct])
    return cc_num.isin(chosen)


def sample_splits(raw: pd.DataFrame, share_pct: int) -> dict[str, pd.DataFrame]:
    """Whole cards -> time split -> clean + history features (the full-data code path)."""
    sample = raw[card_in_sample(raw["cc_num"], share_pct)]
    return build_from_splits(dict(time_split(sample).items()))


def train_and_score(splits: dict[str, pd.DataFrame], recipe: dict) -> tuple[object, dict]:
    train, valid = splits["train"], splits["valid"]
    X_train, y_train = train.drop(columns=LABEL_COL), train[LABEL_COL]
    X_valid, y_valid = valid.drop(columns=LABEL_COL), valid[LABEL_COL]

    pipe = build_model_pipeline(
        recipe["model"],
        recipe["imbalance"],
        params={**recipe["params"], **DETERMINISM},
        drop=recipe["drop"],
    )
    pipe.fit(X_train, y_train)
    p_valid = pipe.predict_proba(X_valid)[:, 1]

    threshold, _ = best_cost_threshold(y_valid, p_valid, X_valid["amt"], FP_COST)
    metrics = {
        **score_metrics(y_valid, p_valid),
        "at_threshold": threshold_metrics(y_valid, p_valid, threshold),
        "rows": {"train": len(train), "valid": len(valid)},
        "frauds": {"train": int(y_train.sum()), "valid": int(y_valid.sum())},
    }
    return pipe, metrics


def judge(pr_auc: float, reference: float, tolerance: float) -> tuple[bool, str]:
    floor = reference - tolerance
    delta = pr_auc - reference
    verdict = "PASS" if pr_auc >= floor else "FAIL"
    return verdict == "PASS", (
        f"{verdict}: PR-AUC {pr_auc:.4f} vs reference {reference:.4f} "
        f"(delta {delta:+.4f}, minimum allowed {floor:.4f})"
    )


def register(pipe, X_example: pd.DataFrame, threshold: float, tracking_uri: str) -> str:
    """Register the gate's model (used by CI to give the container stack a real model)."""
    import mlflow

    from fraud.training.register import log_and_register

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("ci-quality-gate")
    with mlflow.start_run(run_name="quality-gate"):
        return log_and_register(
            pipe, X_example, threshold, tags={"source": "ci-quality-gate (sampled data)"}
        )


def write_summary(lines: list[str]) -> None:
    """Show the result on the GitHub Actions run page (no-op elsewhere)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail if the model recipe's PR-AUC regressed")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--update-reference", action="store_true")
    parser.add_argument("--register-uri", help="also register the model in this MLflow")
    parser.add_argument("--report", type=Path, help="write the metrics as JSON here")
    args = parser.parse_args(argv)

    config = json.loads(args.config.read_text(encoding="utf-8"))
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))
    started = time.monotonic()

    splits = sample_splits(load_raw(args.raw_dir), config["card_share_pct"])
    pipe, metrics = train_and_score(splits, recipe)
    seconds = time.monotonic() - started
    pr_auc = metrics["pr_auc"]
    at_t = metrics["at_threshold"]
    print(
        f"Sample: {metrics['rows']['train']:,} train / {metrics['rows']['valid']:,} valid rows "
        f"({metrics['frauds']['valid']} valid frauds), {seconds:.0f} s"
    )
    print(
        f"Valid: PR-AUC {pr_auc:.4f} | ROC-AUC {metrics['roc_auc']:.4f} | "
        f"recall@0.5%FPR {metrics['recall_at_fpr_0.5pct']:.4f} | "
        f"threshold {at_t['threshold']:.3f}: precision {at_t['precision']:.3f}, "
        f"recall {at_t['recall']:.3f}"
    )
    if args.report:
        args.report.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    if args.update_reference:
        config["reference"] = {
            "pr_auc": round(pr_auc, 6),
            "recall_at_fpr_0.5pct": round(metrics["recall_at_fpr_0.5pct"], 6),
            "measured_on": date.today().isoformat(),
        }
        args.config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(f"Reference updated in {args.config} -> commit it with your change.")
        ok, message = True, "reference updated"
    else:
        ok, message = judge(pr_auc, config["reference"]["pr_auc"], config["tolerance"])
        print(message)

    write_summary(
        [
            "### Model quality gate",
            "",
            "| Metric (validation sample) | Value |",
            "|---|---|",
            f"| PR-AUC | {pr_auc:.4f} |",
            f"| Reference | {config['reference']['pr_auc']:.4f} ± {config['tolerance']} |",
            f"| Recall @ 0.5% FPR | {metrics['recall_at_fpr_0.5pct']:.4f} |",
            f"| Rows train / valid | {metrics['rows']['train']:,} / {metrics['rows']['valid']:,} |",
            "",
            f"**{message}**",
        ]
    )

    if ok and args.register_uri:
        X_valid = splits["valid"].drop(columns=LABEL_COL)
        version = register(pipe, X_valid, at_t["threshold"], args.register_uri)
        print(f"Registered fraud-detector v{version} @champion at {args.register_uri}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
