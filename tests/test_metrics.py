import numpy as np
import pytest

from fraud.training.metrics import (
    best_cost_threshold,
    cost_at_threshold,
    cost_curve,
    recall_at_fpr,
    score_metrics,
    threshold_metrics,
)

Y = np.array([1, 0, 1, 0, 0, 0, 1, 0, 0, 0])
S = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.2, 0.1, 0.05, 0.04, 0.01])
AMT = np.array([100.0, 5, 300, 5, 5, 5, 50, 5, 5, 5])


def test_threshold_metrics_counts() -> None:
    m = threshold_metrics(Y, S, 0.5)  # flags 0.9, 0.8, 0.7
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["alerts"] == 3


def test_recall_at_fpr() -> None:
    assert recall_at_fpr(Y, S, 0.0) == pytest.approx(1 / 3)  # only the 0.9 fraud, no FPs
    assert recall_at_fpr(Y, S, 1 / 7) == pytest.approx(2 / 3)  # one FP allowed
    assert recall_at_fpr(Y, S, 1.0) == 1.0


def test_perfect_scores() -> None:
    m = score_metrics(Y, Y.astype(float))
    assert m["pr_auc"] == 1.0
    assert m["roc_auc"] == 1.0


def brute_force_cost(threshold: float, fp_cost: float) -> float:
    flag = np.greater_equal(S, threshold)
    return AMT[(Y == 1) & ~flag].sum() + fp_cost * ((Y == 0) & flag).sum()


@pytest.mark.parametrize("fp_cost", [0.0, 10.0, 60.0, 1000.0])
def test_cost_curve_matches_brute_force(fp_cost: float) -> None:
    thresholds, costs = cost_curve(Y, S, AMT, fp_cost)
    for t, c in zip(thresholds, costs, strict=True):
        assert c == pytest.approx(brute_force_cost(t, fp_cost))
        assert cost_at_threshold(Y, S, AMT, fp_cost, t) == pytest.approx(c)
    best_t, best_c = best_cost_threshold(Y, S, AMT, fp_cost)
    assert best_c == pytest.approx(min(brute_force_cost(t, fp_cost) for t in [np.inf, *S]))
    assert best_c == pytest.approx(brute_force_cost(best_t, fp_cost))


def test_ties_are_flagged_together() -> None:
    thresholds, _ = cost_curve(Y, S, AMT, 1.0)
    assert list(thresholds).count(0.2) == 1  # two rows share 0.2: one candidate threshold
