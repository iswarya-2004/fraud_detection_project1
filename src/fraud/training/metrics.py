"""Evaluation metrics for imbalanced fraud detection (see docs/problem.md, section 3).

Business numbers used here (FP budgets, the cost of a false alarm) are ASSUMPTIONS, not
agreed requirements (assumptions A4/A5 in docs/problem.md). They are parameters so they
can be changed once the business provides real values.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)

# Illustrative false-positive budgets: the share of legit transactions we may flag.
FPR_BUDGETS = (0.001, 0.005, 0.01)


def recall_at_fpr(y_true, y_score, max_fpr: float) -> float:
    """Highest recall achievable while flagging at most `max_fpr` of legit transactions."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return float(tpr[fpr <= max_fpr].max())


def score_metrics(y_true, y_score) -> dict[str, float]:
    """Threshold-free metrics. PR-AUC is the primary model-comparison metric."""
    out = {
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "brier": float(brier_score_loss(y_true, y_score)),
    }
    for b in FPR_BUDGETS:
        out[f"recall_at_fpr_{b * 100:g}pct"] = recall_at_fpr(y_true, y_score, b)
    return out


def threshold_metrics(y_true, y_score, threshold: float) -> dict[str, float]:
    """Confusion-matrix metrics when flagging transactions with score >= threshold."""
    y = np.asarray(y_true).astype(bool)
    flag = np.asarray(y_score) >= threshold
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    fn, tn = int((~flag & y).sum()), int((~flag & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alerts": tp + fp,
    }


def cost_curve(y_true, y_score, amount, fp_cost: float) -> tuple[np.ndarray, np.ndarray]:
    """Expected cost for every candidate threshold (each distinct score).

    cost(threshold) = sum(amount of missed frauds) + fp_cost * (number of false alarms)

    A missed fraud costs its transaction amount (the chargeback). A false alarm costs a
    fixed `fp_cost` (review time + customer friction). Flagged frauds cost nothing here.
    Returns (thresholds, costs), thresholds descending.
    """
    y = np.asarray(y_true).astype(bool)
    s = np.asarray(y_score, dtype=float)
    a = np.asarray(amount, dtype=float)
    order = np.argsort(-s, kind="stable")
    s, y, a = s[order], y[order], a[order]

    # Flagging the top-k rows: caught fraud amount and false alarms, cumulatively.
    caught_amount = np.cumsum(np.where(y, a, 0.0))
    false_alarms = np.cumsum(~y)
    # Keep the last row of each run of equal scores (a threshold flags all ties).
    last_of_tie = np.r_[s[1:] != s[:-1], True]
    thresholds = s[last_of_tie]
    missed = a[y].sum() - caught_amount[last_of_tie]
    costs = missed + fp_cost * false_alarms[last_of_tie]

    # Also allow "flag nothing" (threshold above every score).
    thresholds = np.r_[np.inf, thresholds]
    costs = np.r_[a[y].sum(), costs]
    return thresholds, costs


def cost_at_threshold(y_true, y_score, amount, fp_cost: float, threshold: float) -> float:
    """Expected cost when flagging rows with score >= threshold (same formula as above)."""
    y = np.asarray(y_true).astype(bool)
    flag = np.asarray(y_score) >= threshold
    missed = np.asarray(amount, dtype=float)[y & ~flag].sum()
    return float(missed + fp_cost * (flag & ~y).sum())


def best_cost_threshold(y_true, y_score, amount, fp_cost: float) -> tuple[float, float]:
    """Threshold with the lowest expected cost, and that cost."""
    thresholds, costs = cost_curve(y_true, y_score, amount, fp_cost)
    i = int(np.argmin(costs))
    return float(thresholds[i]), float(costs[i])
