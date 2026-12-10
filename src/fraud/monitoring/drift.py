"""Step 9.2: data drift and prediction drift. Is today's traffic still like the reference?

The model learned from one period. If the transactions it now scores look different
(other amounts, other categories, other hours), its scores may no longer mean what they
meant at evaluation time. Drift is a WARNING, not proof the model got worse: confirm with
labelled performance (fraud.monitoring.performance) before retraining.

For each feature the model uses, one number says how far the current distribution is
from the reference (the validation period, see fraud.monitoring.reference):

- numeric features: Wasserstein distance divided by the reference's standard deviation
  ("how far, in standard deviations, mass has to move to turn one histogram into the
  other"). Drifted when > 0.1.
- categorical features: Jensen-Shannon distance between the category shares (0 = same
  shares, 1 = no category in common). Drifted when > 0.1.

Evidently's data-drift preset uses the same two measures, with the same 0.1 thresholds,
by default for samples over 1,000 rows; exact values may differ slightly from Evidently's
(e.g. the logarithm base). Evidently itself is not used: its latest release (0.7.23)
does not import with pandas 3, which this project pins (docs/monitoring.md).

Distance measures, unlike p-values, do not become "significant" for tiny differences
just because the sample is large, which suits weekly windows of tens of thousands of
transactions.

Dataset drift: more than 30% of the features drifted (the alert rule in the project guide).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

NUMERIC_THRESHOLD = 0.1
CATEGORICAL_THRESHOLD = 0.1
DATASET_DRIFT_SHARE = 0.3  # alert when MORE than 30% of features drifted
# Below this the distances are too noisy to judge. Measured on held-out validation rows
# (scripts/drift_backtest.py): 500-row windows gave a false dataset-drift alarm in 1 of 50
# runs, 1,000-row windows in 0 of 50 (docs/monitoring.md).
MIN_ROWS = 1000
FLAG_RATE_RATIO_ALERT = 2.0  # flag rate doubled vs the previous window


def numeric_drift(reference: pd.Series, current: pd.Series) -> float:
    """Wasserstein distance in units of the reference's standard deviation.

    Missing values are ignored here (e.g. hours_since_prev_txn on a card's first
    transaction). A constant reference feature uses a floor of 0.001 as its scale.
    """
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    scale = max(float(np.std(ref)), 0.001)
    return float(wasserstein_distance(ref, cur) / scale)


def categorical_drift(reference: pd.Series, current: pd.Series) -> float:
    """Jensen-Shannon distance (base 2, so 0..1) between the two sets of category shares.

    Categories seen on only one side count with share 0 on the other (a brand-new
    category IS drift).
    """
    ref = reference.astype(str).value_counts(normalize=True)
    cur = current.astype(str).value_counts(normalize=True)
    cats = ref.index.union(cur.index)
    if len(cats) == 0 or len(ref) == 0 or len(cur) == 0:
        return float("nan")
    p = ref.reindex(cats, fill_value=0).to_numpy()
    q = cur.reindex(cats, fill_value=0).to_numpy()
    return float(jensenshannon(p, q, base=2))


def feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, categorical: set[str]
) -> list[dict]:
    """One row per feature of `reference`: statistic, threshold, drifted, and a summary."""
    rows = []
    for name in reference.columns:
        if name in categorical:
            stat, method, threshold = (
                categorical_drift(reference[name], current[name]),
                "jensen_shannon",
                CATEGORICAL_THRESHOLD,
            )
            ref_share = reference[name].astype(str).value_counts(normalize=True)
            cur_share = current[name].astype(str).value_counts(normalize=True)
            top = ref_share.index[0] if len(ref_share) else None
            ref_summary = {"top": top, "top_share": round(float(ref_share.iloc[0]), 4)}
            cur_summary = {"top_share": round(float(cur_share.get(top, 0.0)), 4)}
        else:
            stat, method, threshold = (
                numeric_drift(reference[name], current[name]),
                "wasserstein_normed",
                NUMERIC_THRESHOLD,
            )
            ref_summary = {"median": _median(reference[name])}
            cur_summary = {"median": _median(current[name])}
        rows.append(
            {
                "feature": name,
                "method": method,
                "statistic": None if np.isnan(stat) else round(stat, 4),
                "threshold": threshold,
                "drifted": bool(not np.isnan(stat) and stat > threshold),
                "reference": ref_summary,
                "current": cur_summary,
            }
        )
    return rows


def _median(s: pd.Series) -> float | None:
    s = pd.to_numeric(s, errors="coerce").dropna()
    return round(float(s.median()), 4) if len(s) else None


def drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    categorical: set[str],
    reference_scores: pd.Series,
    current_scores: pd.Series,
    threshold: float,
    previous_flag_rate: float | None = None,
    min_rows: int = MIN_ROWS,
) -> dict:
    """Data drift + prediction drift for one window. JSON-ready.

    `reference` / `current` hold the same feature columns. `threshold` is the model's
    review threshold: the flag rate is the share of scores at or above it.
    """
    n_cur = len(current)
    base = {"n_reference": len(reference), "n_current": n_cur, "min_rows": min_rows}
    if n_cur < min_rows:
        return {**base, "status": "insufficient_data"}

    features = feature_drift(reference, current[list(reference.columns)], categorical)
    judged = [f for f in features if f["statistic"] is not None]
    n_drifted = sum(f["drifted"] for f in judged)
    share = n_drifted / len(judged) if judged else 0.0

    score_stat = numeric_drift(reference_scores, current_scores)
    flag_rate = float((current_scores >= threshold).mean())
    ratio = (
        flag_rate / previous_flag_rate
        if previous_flag_rate is not None and previous_flag_rate > 0
        else None
    )
    prediction = {
        "score_statistic": round(score_stat, 4),
        "score_drifted": bool(score_stat > NUMERIC_THRESHOLD),
        "flag_rate": round(flag_rate, 5),
        "reference_flag_rate": round(float((reference_scores >= threshold).mean()), 5),
        "previous_flag_rate": None if previous_flag_rate is None else round(previous_flag_rate, 5),
        "flag_rate_ratio_prev": None if ratio is None else round(ratio, 3),
    }
    dataset_drift = share > DATASET_DRIFT_SHARE
    flag_alert = ratio is not None and ratio >= FLAG_RATE_RATIO_ALERT
    return {
        **base,
        "status": "alert" if dataset_drift or flag_alert else "ok",
        "n_features": len(judged),
        "n_drifted": n_drifted,
        "share_drifted": round(share, 4),
        "dataset_drift": dataset_drift,
        "drifted_features": [f["feature"] for f in judged if f["drifted"]],
        "features": features,
        "prediction": prediction,
    }
