"""Step 9.3: model performance from DELAYED labels (precision, recall, PR-AUC per week).

Labels arrive weeks after the prediction, from two sources (the `feedback` table):
- analysts label transactions from the review queue (flagged ones);
- chargebacks arrive when a cardholder disputes a transaction that went through.

So the truth about a week is only (nearly) complete after a waiting period. Rules used:

1. A week is MATURE once `label_delay_days` have passed since it ended (default 30 days:
   ASSUMPTION, most chargebacks arrive within that time; card networks allow longer).
   Immature weeks are reported as "pending", never as performance numbers.
2. In a mature week, an APPROVED transaction without a label is assumed legitimate:
   had it been fraud, a chargeback would have arrived.
3. A FLAGGED (review/block) transaction without a label stays UNKNOWN and is left out.
   Blocked transactions never get a chargeback (the money never moved), so "no label"
   proves nothing for them. The share left out is reported as label coverage.

Consequences: recall = caught frauds / all confirmed frauds. Frauds hidden among unknown
flagged rows would be caught ones, so the measured recall is a LOWER bound when coverage
is below 100%. Precision is measured on labelled flagged rows only.

Alert: recall below 0.70 in a mature week with at least `min_frauds` confirmed frauds
(a week with 3 frauds can show 33% recall by chance; that is noise, not decay).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
from sklearn.metrics import average_precision_score

LABEL_DELAY_DAYS = 30
MIN_FRAUDS = 20
RECALL_ALERT = 0.70
FLAGGED = ("review", "block")


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def week_metrics(g: pd.DataFrame) -> dict:
    """Counts and metrics for one mature week (rows: score, decision, is_fraud)."""
    flagged = g["decision"].isin(FLAGGED)
    labelled = g["is_fraud"].notna()
    fraud = g["is_fraud"].fillna(False).astype(bool)

    # Rule 2 and 3: approved + unlabelled -> legit; flagged + unlabelled -> unknown.
    known = labelled | ~flagged
    tp = int((flagged & labelled & fraud).sum())
    fn = int((~flagged & fraud).sum())  # approved, then a chargeback said fraud
    flagged_labelled = int((flagged & labelled).sum())

    y = fraud[known].to_numpy()
    pr_auc = (
        round(float(average_precision_score(y, g.loc[known, "score"])), 4)
        if 0 < y.sum() < len(y)
        else None
    )
    return {
        "scored": len(g),
        "flagged": int(flagged.sum()),
        "labelled": int(labelled.sum()),
        "confirmed_fraud": tp + fn,
        "caught_fraud": tp,
        "missed_fraud": fn,
        "recall": _ratio(tp, tp + fn),
        "precision": _ratio(tp, flagged_labelled),
        "pr_auc": pr_auc,
        "flagged_label_coverage": _ratio(flagged_labelled, int(flagged.sum())),
    }


def weekly_performance(
    df: pd.DataFrame,
    now: datetime,
    *,
    label_delay_days: int = LABEL_DELAY_DAYS,
    min_frauds: int = MIN_FRAUDS,
) -> dict:
    """Per-week report. `df`: trans_time, score, decision, is_fraud (None = no label).

    Weeks start on Monday (transaction time). `now` must be naive, like trans_time.
    """
    weeks = []
    if len(df):
        start = pd.to_datetime(df["trans_time"]).dt.to_period("W-SUN").dt.start_time
        for week_start, g in df.groupby(start):
            week_end = week_start + timedelta(days=7)
            row = {"week_start": week_start.date().isoformat(), "scored": len(g)}
            if week_end + timedelta(days=label_delay_days) > pd.Timestamp(now):
                row["status"] = "pending"
                row["labelled"] = int(g["is_fraud"].notna().sum())
            else:
                row.update(week_metrics(g))
                if row["confirmed_fraud"] < min_frauds:
                    row["status"] = "too_few_frauds"
                elif row["recall"] < RECALL_ALERT:
                    row["status"] = "alert"
                else:
                    row["status"] = "ok"
            weeks.append(row)

    judged = [w for w in weeks if w["status"] in ("ok", "alert")]
    latest = judged[-1] if judged else None
    return {
        "label_delay_days": label_delay_days,
        "min_frauds": min_frauds,
        "recall_alert_below": RECALL_ALERT,
        "weeks": weeks,
        "latest_mature_week": latest,
        "status": "insufficient_data" if latest is None else latest["status"],
    }
