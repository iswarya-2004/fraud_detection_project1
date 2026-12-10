"""Step 10.1: retrain a CHALLENGER on recent data and compare it with the CHAMPION.

    python -m fraud.training.retrain --cutoff 2020-12-31 --tracking-uri http://127.0.0.1:5000

Never retrains straight into production. The flow:

1. Windows, all ending at `--cutoff` (= "today, labels complete up to here"):

       |---- train (12 months) ----|-- threshold (4 w) --|-- holdout (6 w) --| cutoff

   - train: fit the champion's recipe (configs/best_params_lgbm.json) on recent data;
   - threshold: choose the challenger's cost-optimal threshold (same rule as Phase 3);
   - holdout: the most recent labelled weeks. NEITHER model has seen them.
2. Score champion (from the registry) and challenger on the same holdout.
3. Promotion gate (configs/promotion.json, see `gate`). The result is a report and a
   registered model version with the alias `challenger` and the gate verdict as a tag.
4. A human runs shadow mode and then `python -m fraud.training.promote` (Step 10.2).

Labels come from the dataset here, the "label store" of this project. In production they
would come from the feedback table, mature labels only (docs/monitoring.md, §5).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud.data.load import PROJECT_ROOT
from fraud.data.validate import LABEL_COL, TIME_COL
from fraud.features.make_dataset import PROCESSED_DIR, SPLITS
from fraud.features.velocity import CARD_COL
from fraud.training.metrics import (
    best_cost_threshold,
    cost_at_threshold,
    score_metrics,
    threshold_metrics,
)
from fraud.training.models import build_model_pipeline
from fraud.training.quality_gate import DETERMINISM, FP_COST, RECIPE_PATH

GATE_PATH = PROJECT_ROOT / "configs" / "promotion.json"
REPORT_DIR = PROJECT_ROOT / "reports"
CHALLENGER_ALIAS = "challenger"


@dataclass(frozen=True)
class Windows:
    train_start: pd.Timestamp
    threshold_start: pd.Timestamp
    holdout_start: pd.Timestamp
    cutoff: pd.Timestamp

    @classmethod
    def ending_at(
        cls, cutoff: str, train_months: int = 12, threshold_weeks: int = 4, holdout_weeks: int = 6
    ) -> Windows:
        end = pd.Timestamp(cutoff).normalize() + pd.Timedelta(days=1)  # cutoff day included
        holdout = end - pd.Timedelta(weeks=holdout_weeks)
        threshold = holdout - pd.Timedelta(weeks=threshold_weeks)
        return cls(threshold - pd.DateOffset(months=train_months), threshold, holdout, end)

    def slice(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        t = pd.to_datetime(df[TIME_COL])
        bounds = {
            "train": (self.train_start, self.threshold_start),
            "threshold": (self.threshold_start, self.holdout_start),
            "holdout": (self.holdout_start, self.cutoff),
        }
        return {k: df[(t >= lo) & (t < hi)] for k, (lo, hi) in bounds.items()}

    def as_dict(self) -> dict[str, str]:
        return {k: v.date().isoformat() for k, v in asdict(self).items()}


def load_labelled(processed_dir: Path = PROCESSED_DIR) -> pd.DataFrame:
    """Every labelled transaction with point-in-time features, in time order."""
    frames = [pd.read_parquet(processed_dir / f"{s}.parquet") for s in SPLITS]
    return pd.concat(frames, ignore_index=True).sort_values(TIME_COL, kind="stable")


def train_challenger(train: pd.DataFrame, threshold_slice: pd.DataFrame, recipe: dict):
    """Fit the recipe on `train`; pick the cost-optimal threshold on `threshold_slice`."""
    pipe = build_model_pipeline(
        recipe["model"],
        recipe["imbalance"],
        params={**recipe["params"], **DETERMINISM},
        drop=recipe["drop"],
    )
    pipe.fit(train.drop(columns=LABEL_COL), train[LABEL_COL])
    X, y = threshold_slice.drop(columns=LABEL_COL), threshold_slice[LABEL_COL]
    threshold, _ = best_cost_threshold(y, pipe.predict_proba(X)[:, 1], X["amt"], FP_COST)
    return pipe, threshold


def evaluate(scores: np.ndarray, holdout: pd.DataFrame, threshold: float) -> dict:
    y, amt = holdout[LABEL_COL], holdout["amt"]
    at = threshold_metrics(y, scores, threshold)
    return {
        **score_metrics(y, scores),
        "threshold": threshold,
        "recall": at["recall"],
        "precision": at["precision"],
        "flag_rate": at["alerts"] / len(holdout),
        "alerts": at["alerts"],
        "cost": cost_at_threshold(y, scores, amt, FP_COST, threshold),
    }


def card_bootstrap(
    y: np.ndarray, cards: np.ndarray, s_champion, s_challenger, n: int = 300, seed: int = 0
) -> dict:
    """Paired bootstrap of PR-AUC(challenger) - PR-AUC(champion), resampling whole CARDS.

    Rows of one card are not independent (same person, same habits), so resampling rows
    would make the interval too narrow. Each round draws cards with replacement and
    weights every row by how often its card was drawn; both models are scored on the
    same draw ("paired"), so shared luck cancels out.
    """
    rng = np.random.default_rng(seed)
    codes, uniques = pd.factorize(cards)
    diffs = []
    for _ in range(n):
        counts = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        w = counts[codes]
        if y[w > 0].sum() == 0:
            continue
        diffs.append(
            average_precision_score(y, s_challenger, sample_weight=w)
            - average_precision_score(y, s_champion, sample_weight=w)
        )
    d = np.asarray(diffs)
    return {
        "rounds": len(d),
        "mean_gain": round(float(d.mean()), 4),
        "ci90": [round(float(np.quantile(d, 0.05)), 4), round(float(np.quantile(d, 0.95)), 4)],
        "share_challenger_better": round(float((d > 0).mean()), 3),
    }


def gate(champion: dict, challenger: dict, boot: dict, rules: dict) -> tuple[bool, list[dict]]:
    """Promotion rules. Every rule must pass. Returns (passed, checks)."""
    checks = [
        {
            "rule": "PR-AUC gain is real: lower end of the 90% bootstrap interval > "
            f"{rules['min_pr_auc_gain_ci_low']}",
            "value": boot["ci90"][0],
            "passed": boot["ci90"][0] > rules["min_pr_auc_gain_ci_low"],
        },
        {
            "rule": "expected cost (missed fraud $ + $10 per false alarm) not higher",
            "value": round(challenger["cost"] - champion["cost"], 2),
            "passed": challenger["cost"] <= champion["cost"],
        },
        {
            "rule": f"recall at its threshold not more than {rules['max_recall_drop']} below",
            "value": round(challenger["recall"] - champion["recall"], 4),
            "passed": challenger["recall"] >= champion["recall"] - rules["max_recall_drop"],
        },
        {
            "rule": "flag rate (analyst workload) within "
            f"{rules['flag_rate_ratio'][0]}x-{rules['flag_rate_ratio'][1]}x of the champion's",
            "value": round(challenger["flag_rate"] / max(champion["flag_rate"], 1e-12), 3),
            "passed": rules["flag_rate_ratio"][0]
            <= challenger["flag_rate"] / max(champion["flag_rate"], 1e-12)
            <= rules["flag_rate_ratio"][1],
        },
    ]
    return all(c["passed"] for c in checks), checks


def run(
    df: pd.DataFrame,
    windows: Windows,
    recipe: dict,
    rules: dict,
    champion_pipe,
    champion_threshold: float,
    bootstrap_rounds: int = 300,
) -> tuple[object, dict]:
    parts = windows.slice(df)
    for name, part in parts.items():
        if part[LABEL_COL].sum() == 0:
            raise ValueError(f"No fraud in the {name} window {windows.as_dict()}: cannot train")
    challenger, threshold = train_challenger(parts["train"], parts["threshold"], recipe)
    holdout = parts["holdout"]
    X = holdout.drop(columns=LABEL_COL)
    s_chal = challenger.predict_proba(X)[:, 1]
    s_champ = champion_pipe.predict_proba(X)[:, 1]
    m_champ = evaluate(s_champ, holdout, champion_threshold)
    m_chal = evaluate(s_chal, holdout, threshold)
    boot = card_bootstrap(
        holdout[LABEL_COL].to_numpy(),
        holdout[CARD_COL].to_numpy(),
        s_champ,
        s_chal,
        n=bootstrap_rounds,
    )
    passed, checks = gate(m_champ, m_chal, boot, rules)
    report = {
        "windows": windows.as_dict(),
        "rows": {k: len(v) for k, v in parts.items()},
        "frauds": {k: int(v[LABEL_COL].sum()) for k, v in parts.items()},
        "champion": m_champ,
        "challenger": m_chal,
        "bootstrap": boot,
        "gate": {"passed": passed, "checks": checks},
    }
    return challenger, report


def main(argv: list[str] | None = None) -> int:
    from fraud.serving.model import load_champion
    from fraud.settings import CHAMPION_ALIAS, DEFAULT_TRACKING_URI, MODEL_NAME

    parser = argparse.ArgumentParser(description="Retrain a challenger and compare it")
    parser.add_argument("--cutoff", required=True, help="last day with complete labels")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--holdout-weeks", type=int, default=6)
    parser.add_argument("--recipe", type=Path, default=RECIPE_PATH)
    parser.add_argument("--no-register", action="store_true", help="report only")
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)
    # MLflow prints "🏃 View run ..." for HTTP tracking servers; a Windows console
    # (cp1252) cannot encode it and the run crashed AFTER registering (rehearsal, Phase 10).
    sys.stdout.reconfigure(errors="replace")

    import mlflow

    champion = load_champion(
        SimpleNamespace(
            mlflow_tracking_uri=args.tracking_uri,
            model_name=MODEL_NAME,
            model_alias=CHAMPION_ALIAS,
            block_threshold=1.0,
        )
    )
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    rules = json.loads(GATE_PATH.read_text(encoding="utf-8"))
    windows = Windows.ending_at(args.cutoff, args.train_months, holdout_weeks=args.holdout_weeks)
    print(f"Windows: {windows.as_dict()}  champion: v{champion.version}")

    df = load_labelled()
    challenger, report = run(
        df,
        windows,
        recipe,
        rules,
        champion.pipeline,
        champion.threshold,
        args.bootstrap,
    )
    report["champion"]["version"] = champion.version
    report["created_at"] = datetime.now(UTC).isoformat(timespec="seconds")

    if not args.no_register:
        from fraud.training.register import log_and_register

        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment("retraining")
        holdout_X = windows.slice(df)["holdout"].drop(columns=LABEL_COL)
        with mlflow.start_run(run_name=f"challenger-{args.cutoff}"):
            mlflow.log_params({f"window_{k}": v for k, v in windows.as_dict().items()})
            mlflow.log_metrics(
                {f"holdout_{k}": float(v) for k, v in report["challenger"].items()}
                | {
                    f"champion_holdout_{k}": float(v)
                    for k, v in report["champion"].items()
                    if k != "version"
                }
            )
            version = log_and_register(
                challenger,
                holdout_X,
                report["challenger"]["threshold"],
                tags={
                    "source": f"retrain cutoff={args.cutoff}",
                    "gate": "pass" if report["gate"]["passed"] else "fail",
                    "compared_with_champion": champion.version,
                },
                alias=CHALLENGER_ALIAS,
            )
        report["challenger"]["version"] = version

    path = args.report or REPORT_DIR / f"retrain_{args.cutoff}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    _print(report)
    print(f"Report: {path}")
    return 0


def _print(r: dict) -> None:
    print(f"rows {r['rows']}  frauds {r['frauds']}")
    for who in ("champion", "challenger"):
        m = r[who]
        print(
            f"  {who:10s} v{m.get('version', '?'):>3}  PR-AUC {m['pr_auc']:.4f}  threshold "
            f"{m['threshold']:.3f}  recall {m['recall']:.3f}  precision {m['precision']:.3f}  "
            f"flag rate {m['flag_rate']:.3%}  cost ${m['cost']:,.0f}"
        )
    b = r["bootstrap"]
    print(
        f"  PR-AUC gain {b['mean_gain']:+.4f}, 90% CI {b['ci90']}, challenger better in "
        f"{b['share_challenger_better']:.0%} of {b['rounds']} card resamples"
    )
    for c in r["gate"]["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['rule']}: {c['value']}")
    verdict = "PASS -> shadow, then promote" if r["gate"]["passed"] else "FAIL -> keep champion"
    print("  GATE:", verdict)


if __name__ == "__main__":
    raise SystemExit(main())
