"""Step 5.3: the numbers behind the dashboard's monitoring page.

A pure function of a DataFrame of predictions, so it is tested without a database.

These are *service* metrics (volume, decisions, score distribution, latency), the fast
signals available right away. Model quality needs labels, which arrive weeks later, and
the labels that do exist here are biased (analysts mostly label what was flagged), so
they are reported as counts with that caveat, not as recall. Drift and labelled
performance come from the Phase 9 batch jobs (fraud.monitoring.jobs).
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

LATENCY_TARGET_MS = 100.0  # NFR-1: p95 under 100 ms for a single prediction
SCORE_BINS = 20
DECISIONS = ("approve", "review", "block")


def _pct(values: pd.Series, q: float) -> float | None:
    values = values.dropna()
    return round(float(np.percentile(values, q)), 2) if len(values) else None


def summarize(df: pd.DataFrame, since: datetime, until: datetime) -> dict:
    """Summary of predictions in [since, until]. `df` has the MONITORING_COLUMNS."""
    n = len(df)
    counts = {d: int((df["decision"] == d).sum()) for d in DECISIONS}

    created = pd.to_datetime(df["created_at"], utc=True)
    daily = []
    if n:
        for day, g in df.groupby(created.dt.date):
            daily.append(
                {
                    "date": day.isoformat(),
                    "count": len(g),
                    **{d: int((g["decision"] == d).sum()) for d in DECISIONS},
                    "p95_latency_ms": _pct(g["latency_ms"], 95),
                }
            )

    edges = np.linspace(0, 1, SCORE_BINS + 1)
    hist, _ = np.histogram(df["score"].to_numpy(dtype=float), bins=edges)
    histogram = [
        {"bin_start": round(float(lo), 2), "bin_end": round(float(hi), 2), "count": int(c)}
        for lo, hi, c in zip(edges[:-1], edges[1:], hist, strict=True)
    ]

    labelled = df[df["is_fraud"].notna()]
    flagged_labelled = labelled[labelled["decision"].isin(["review", "block"])]
    labels = {
        "labelled": len(labelled),
        "confirmed_fraud": int(labelled["is_fraud"].astype(bool).sum()),
        "flagged_labelled": len(flagged_labelled),
        # Share of labelled flagged transactions that really were fraud. Biased: only
        # transactions someone chose to label are counted.
        "flagged_precision": (
            round(float(flagged_labelled["is_fraud"].astype(bool).mean()), 4)
            if len(flagged_labelled)
            else None
        ),
    }

    return {
        "since": since,
        "until": until,
        "total": n,
        "decisions": counts,
        "review_rate": round(counts["review"] / n, 4) if n else None,
        "block_rate": round(counts["block"] / n, 4) if n else None,
        "no_history_share": (
            round(float((~df["history_available"].astype(bool)).mean()), 4) if n else None
        ),
        "latency_ms": {
            "p50": _pct(df["latency_ms"], 50),
            "p95": _pct(df["latency_ms"], 95),
            "p99": _pct(df["latency_ms"], 99),
            "target_p95": LATENCY_TARGET_MS,
        },
        "daily": daily,
        "score_histogram": histogram,
        "labels": labels,
        "drift": None,  # filled from the latest drift report by the API route
    }
