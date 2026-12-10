"""Step 9.2: drift statistics and the drift report."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fraud.monitoring.drift import (
    categorical_drift,
    drift_report,
    feature_drift,
    numeric_drift,
)

RNG = np.random.default_rng(0)


def test_numeric_drift_is_small_for_the_same_distribution() -> None:
    a = pd.Series(RNG.normal(50, 10, 5000))
    b = pd.Series(RNG.normal(50, 10, 5000))
    assert numeric_drift(a, b) < 0.05


def test_numeric_drift_is_measured_in_reference_standard_deviations() -> None:
    a = pd.Series(RNG.normal(0, 1, 20_000))
    # Shifting every value by half a standard deviation moves all mass 0.5 sigma.
    assert numeric_drift(a, a + 0.5) == pytest.approx(0.5, abs=0.01)


def test_numeric_drift_ignores_missing_values_and_constant_references() -> None:
    a = pd.Series([1.0, np.nan, 1.0, 1.0])
    assert numeric_drift(a, pd.Series([1.0, 1.0, np.nan])) == 0.0
    # Constant reference: std 0 -> floor of 0.001, so any change is big.
    assert numeric_drift(a, pd.Series([1.1, 1.1])) > 1
    assert np.isnan(numeric_drift(pd.Series([np.nan]), pd.Series([1.0])))


def test_categorical_drift_bounds() -> None:
    a = pd.Series(["x", "y"] * 50)
    assert categorical_drift(a, a.sample(frac=1, random_state=0)) == pytest.approx(0.0)
    assert categorical_drift(a, pd.Series(["z"] * 10)) == pytest.approx(1.0)


def test_a_new_category_is_drift() -> None:
    ref = pd.Series(["x"] * 50 + ["y"] * 50)
    cur = pd.Series(["x"] * 35 + ["y"] * 35 + ["new"] * 30)
    assert categorical_drift(ref, cur) > 0.1


def test_feature_drift_rows() -> None:
    ref = pd.DataFrame({"amt": RNG.normal(50, 10, 2000), "category": ["a", "b"] * 1000})
    cur = pd.DataFrame({"amt": RNG.normal(80, 10, 2000), "category": ["a", "b"] * 1000})
    rows = {r["feature"]: r for r in feature_drift(ref, cur, {"category"})}
    assert rows["amt"]["drifted"] and rows["amt"]["method"] == "wasserstein_normed"
    assert rows["amt"]["current"]["median"] > rows["amt"]["reference"]["median"]
    assert not rows["category"]["drifted"] and rows["category"]["method"] == "jensen_shannon"
    assert rows["category"]["reference"]["top_share"] == 0.5


def _frames(n: int, shift: float = 0.0):
    ref = pd.DataFrame(
        {
            "a": RNG.normal(0, 1, 5000),
            "b": RNG.normal(0, 1, 5000),
            "c": RNG.choice(["x", "y", "z"], 5000),
        }
    )
    cur = pd.DataFrame(
        {
            "a": RNG.normal(shift, 1, n),
            "b": RNG.normal(0, 1, n),
            "c": RNG.choice(["x", "y", "z"], n),
        }
    )
    return ref, cur


def _report(ref, cur, cur_scores=None, previous=None, min_rows=100):
    ref_scores = pd.Series(RNG.uniform(0, 1, len(ref)) ** 8)  # mostly low, like fraud scores
    if cur_scores is None:
        cur_scores = pd.Series(RNG.uniform(0, 1, len(cur)) ** 8)
    return drift_report(
        ref,
        cur,
        categorical={"c"},
        reference_scores=ref_scores,
        current_scores=cur_scores,
        threshold=0.4,
        previous_flag_rate=previous,
        min_rows=min_rows,
    )


def test_report_without_drift_is_ok() -> None:
    ref, cur = _frames(2000)
    r = _report(ref, cur, previous=0.1)  # about the same flag rate as now: no alert
    assert r["status"] == "ok" and r["n_drifted"] == 0 and r["share_drifted"] == 0
    assert not r["dataset_drift"] and r["drifted_features"] == []
    assert r["prediction"]["reference_flag_rate"] == pytest.approx(1 - 0.4 ** (1 / 8), abs=0.02)


def test_one_drifted_feature_out_of_three_is_dataset_drift() -> None:
    """1/3 = 33% > the 30% rule."""
    ref, cur = _frames(2000, shift=1.0)
    r = _report(ref, cur)
    assert r["drifted_features"] == ["a"] and r["share_drifted"] == pytest.approx(0.3333)
    assert r["dataset_drift"] and r["status"] == "alert"


def test_flag_rate_doubling_is_an_alert_even_without_feature_drift() -> None:
    ref, cur = _frames(1000)
    scores = pd.Series(np.r_[np.full(200, 0.9), np.full(800, 0.01)])  # 20% flagged
    r = _report(ref, cur, cur_scores=scores, previous=0.05)
    p = r["prediction"]
    assert p["flag_rate"] == 0.2 and p["flag_rate_ratio_prev"] == 4.0
    assert p["score_drifted"]
    assert not r["dataset_drift"] and r["status"] == "alert"


def test_no_previous_window_means_no_ratio() -> None:
    ref, cur = _frames(500)
    assert _report(ref, cur, previous=None)["prediction"]["flag_rate_ratio_prev"] is None
    assert _report(ref, cur, previous=0.0)["prediction"]["flag_rate_ratio_prev"] is None


def test_too_few_rows_are_not_judged() -> None:
    ref, cur = _frames(99)
    r = _report(ref, cur, min_rows=100)
    assert r == {
        "n_reference": 5000,
        "n_current": 99,
        "min_rows": 100,
        "status": "insufficient_data",
    }
