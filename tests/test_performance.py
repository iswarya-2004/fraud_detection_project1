"""Step 9.3: performance from delayed labels."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from fraud.monitoring.performance import week_metrics, weekly_performance

MONDAY = datetime(2026, 1, 5, 12, 0)


def _week(start: datetime = MONDAY) -> pd.DataFrame:
    """A week with a known answer.

    flagged + analyst fraud      6   (caught)
    flagged + analyst legit      4
    flagged, no label            2   (unknown: left out)
    approved + chargeback fraud  2   (missed)
    approved, no label         100   (assumed legit after the delay)
    """
    rows = (
        [(0.9, "block", True)] * 3
        + [(0.6, "review", True)] * 3
        + [(0.5, "review", False)] * 4
        + [(0.95, "block", None)] * 2
        + [(0.2, "approve", True)] * 2
        + [(0.05, "approve", None)] * 100
    )
    df = pd.DataFrame(rows, columns=["score", "decision", "is_fraud"])
    df["trans_time"] = start
    return df


def test_week_metrics_apply_the_label_rules() -> None:
    m = week_metrics(_week())
    assert m["confirmed_fraud"] == 8 and m["caught_fraud"] == 6 and m["missed_fraud"] == 2
    assert m["recall"] == 0.75  # 6 / (6 + 2)
    assert m["precision"] == 0.6  # 6 / 10 labelled flagged
    assert m["flagged_label_coverage"] == pytest.approx(10 / 12, abs=1e-4)
    assert m["scored"] == 114 and m["flagged"] == 12 and m["labelled"] == 12


def test_unlabelled_flagged_rows_are_left_out_of_pr_auc() -> None:
    from sklearn.metrics import average_precision_score

    df = _week()
    known = df[~((df["decision"] != "approve") & df["is_fraud"].isna())]
    expected = average_precision_score(known["is_fraud"].fillna(False).astype(bool), known["score"])
    assert week_metrics(df)["pr_auc"] == pytest.approx(expected, abs=1e-4)


def test_recent_weeks_are_pending() -> None:
    now = datetime(2026, 1, 20)  # the week ended Jan 12: only 8 days ago
    r = weekly_performance(_week(), now, label_delay_days=30, min_frauds=1)
    assert r["weeks"][0]["status"] == "pending" and "recall" not in r["weeks"][0]
    assert r["latest_mature_week"] is None and r["status"] == "insufficient_data"


def test_mature_week_status() -> None:
    now = datetime(2026, 3, 1)
    ok = weekly_performance(_week(), now, label_delay_days=30, min_frauds=5)
    assert ok["status"] == "ok" and ok["latest_mature_week"]["recall"] == 0.75
    few = weekly_performance(_week(), now, label_delay_days=30, min_frauds=20)
    assert few["weeks"][0]["status"] == "too_few_frauds" and few["status"] == "insufficient_data"


def test_low_recall_is_an_alert_and_weeks_are_reported_in_order() -> None:
    bad = _week(datetime(2026, 1, 14))  # a Wednesday: belongs to the week of Jan 12
    bad.loc[bad["decision"] == "approve", "is_fraud"] = True  # 102 missed frauds
    df = pd.concat([_week(), bad])
    r = weekly_performance(df, datetime(2026, 3, 1), label_delay_days=30, min_frauds=5)
    assert [w["week_start"] for w in r["weeks"]] == ["2026-01-05", "2026-01-12"]
    assert [w["status"] for w in r["weeks"]] == ["ok", "alert"]
    assert r["status"] == "alert" and r["latest_mature_week"]["week_start"] == "2026-01-12"


def test_empty_input() -> None:
    empty = pd.DataFrame(columns=["trans_time", "score", "decision", "is_fraud"])
    r = weekly_performance(empty, datetime(2026, 3, 1))
    assert r["weeks"] == [] and r["status"] == "insufficient_data"
