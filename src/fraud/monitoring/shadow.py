"""Phase 10: compare champion and shadow (challenger) on the SAME live transactions.

Two questions, answered separately:

1. "How differently would it act?" Needs no labels, so it is known from day one:
   agreement rate, flag rate of each model (analyst workload), score correlation, and
   the two kinds of disagreement (only the champion flags / only the challenger flags).
2. "Would it be more right?" Needs MATURE labels (same rules as fraud.monitoring.
   performance): rows older than `label_delay_days`; an approved row without a label
   counts as legitimate (a chargeback would have come); a flagged row without a label is
   unknown and left out.

Honest limit of (2): labels only exist where the CHAMPION's decision produced them
(analysts review what the champion flags). A fraud that only the challenger would have
flagged is still found (it was approved, then charged back). But a row that only the
champion flagged and nobody labelled is unknown for BOTH models. The comparison is
fair for recall; precision rests on the "approved + no chargeback = legit" assumption.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from sklearn.metrics import average_precision_score

from fraud.monitoring.performance import FLAGGED, LABEL_DELAY_DAYS, MIN_FRAUDS

MAX_RECALL_DROP = 0.02  # same tolerance as configs/promotion.json
FLAG_RATE_RATIO = (0.5, 2.0)


def _r(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4)


def _div(a: int, b: int) -> float | None:
    return _r(a / b) if b else None


def live_comparison(df: pd.DataFrame) -> dict:
    champ = df["decision"].isin(FLAGGED)
    shadow = df["shadow_decision"].isin(FLAGGED)
    corr = df["score"].corr(df["shadow_score"], method="spearman") if len(df) > 1 else None
    return {
        "scored": len(df),
        "decision_agreement": _div(int((df["decision"] == df["shadow_decision"]).sum()), len(df)),
        "champion_flag_rate": _div(int(champ.sum()), len(df)),
        "shadow_flag_rate": _div(int(shadow.sum()), len(df)),
        "flag_rate_ratio": _div(int(shadow.sum()), int(champ.sum())),
        "only_champion_flags": int((champ & ~shadow).sum()),
        "only_shadow_flags": int((~champ & shadow).sum()),
        "score_rank_correlation": _r(corr),
    }


def labelled_comparison(df: pd.DataFrame) -> dict:
    champ = df["decision"].isin(FLAGGED)
    shadow = df["shadow_decision"].isin(FLAGGED)
    labelled = df["is_fraud"].notna()
    fraud = df["is_fraud"].fillna(False).astype(bool)
    known = labelled | ~champ  # rule 2 and 3, judged by what the CHAMPION did
    frauds = int((known & fraud).sum())
    out = {"known_rows": int(known.sum()), "confirmed_fraud": frauds}
    y = fraud[known].to_numpy()
    rankable = 0 < y.sum() < len(y)  # PR-AUC needs both classes
    for name, flags, scores in (
        ("champion", champ, df["score"]),
        ("shadow", shadow, df["shadow_score"]),
    ):
        tp = int((known & flags & fraud).sum())
        out[name] = {
            "recall": _div(tp, frauds),
            "precision": _div(tp, int((known & flags).sum())),
            "pr_auc": _r(average_precision_score(y, scores[known])) if rankable else None,
        }
    return out


def shadow_report(
    df: pd.DataFrame,
    now: datetime,
    *,
    label_delay_days: int = LABEL_DELAY_DAYS,
    min_frauds: int = MIN_FRAUDS,
) -> dict:
    """`df`: rows from repository.shadow_rows. Only the NEWEST shadow version is judged."""
    if df.empty:
        return {"status": "insufficient_data", "reason": "no shadow predictions in the window"}
    df = df.sort_values("trans_time")
    version = str(df["shadow_model_version"].iloc[-1])
    df = df[df["shadow_model_version"].astype(str) == version]
    mature = df[pd.to_datetime(df["trans_time"]) < pd.Timestamp(now) - timedelta(label_delay_days)]
    report = {
        "shadow_model_version": version,
        "champion_model_versions": sorted(df["model_version"].astype(str).unique().tolist()),
        "first_seen": str(df["trans_time"].iloc[0]),
        "last_seen": str(df["trans_time"].iloc[-1]),
        "label_delay_days": label_delay_days,
        "live": live_comparison(df),
        "mature_rows": len(mature),
    }
    if mature.empty:
        report |= {"status": "insufficient_data", "reason": "no mature (labelled) rows yet"}
        return report
    labelled = labelled_comparison(mature)
    report["labelled"] = labelled
    if labelled["confirmed_fraud"] < min_frauds:
        report |= {
            "status": "insufficient_data",
            "reason": f"{labelled['confirmed_fraud']} confirmed frauds (< {min_frauds})",
        }
        return report

    c, s = labelled["champion"], labelled["shadow"]
    ratio = report["live"]["flag_rate_ratio"]
    checks = {
        "recall_not_worse": s["recall"] >= c["recall"] - MAX_RECALL_DROP,
        "pr_auc_not_worse": (s["pr_auc"] or 0) >= (c["pr_auc"] or 0),
        "workload_similar": ratio is not None and FLAG_RATE_RATIO[0] <= ratio <= FLAG_RATE_RATIO[1],
    }
    report["checks"] = checks
    report["status"] = "ok" if all(checks.values()) else "alert"
    report["recommendation"] = (
        "shadow results support promotion (a human decides: fraud.training.promote)"
        if all(checks.values())
        else "do not promote: " + ", ".join(k for k, v in checks.items() if not v)
    )
    return report
