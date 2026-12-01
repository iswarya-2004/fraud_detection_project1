"""Point-in-time tests on a hand-built timeline where every expected value is known."""

import math

import pandas as pd
import pytest

from fraud.features.velocity import HISTORY_FEATURES, add_velocity

TIME = "trans_date_trans_time"


@pytest.fixture
def timeline() -> pd.DataFrame:
    rows = [
        # card, time,                 amt,  id
        (1, "2019-01-01 00:00:00", 10.0, "a0"),
        (1, "2019-01-01 00:30:00", 20.0, "a1"),
        (1, "2019-01-01 01:15:00", 30.0, "a2"),
        (1, "2019-01-02 00:20:00", 40.0, "a3"),
        (2, "2019-01-01 00:10:00", 99.0, "b0"),  # other card: must never be counted for card 1
    ]
    df = pd.DataFrame(rows, columns=["cc_num", TIME, "amt", "trans_num"])
    df[TIME] = pd.to_datetime(df[TIME])
    return df


def by_id(df: pd.DataFrame) -> pd.DataFrame:
    return add_velocity(df).set_index("trans_num")


def test_first_transaction_has_no_history(timeline: pd.DataFrame) -> None:
    a0 = by_id(timeline).loc["a0"]
    assert a0["txn_count_1h"] == 0
    assert a0["txn_count_24h"] == 0
    assert a0["amt_sum_24h"] == 0
    assert a0["amt_to_card_mean_ratio"] == 1.0
    assert math.isnan(a0["hours_since_prev_txn"])


def test_current_transaction_is_excluded(timeline: pd.DataFrame) -> None:
    a2 = by_id(timeline).loc["a2"]  # 01:15. 1h window is [00:15, 01:15): only a1
    assert a2["txn_count_1h"] == 1
    assert a2["txn_count_24h"] == 2  # a0, a1 (not a2 itself)
    assert a2["amt_sum_24h"] == 30.0  # 10 + 20
    assert a2["amt_to_card_mean_ratio"] == pytest.approx(30 / 15)
    assert a2["hours_since_prev_txn"] == pytest.approx(0.75)


def test_window_drops_old_transactions(timeline: pd.DataFrame) -> None:
    a3 = by_id(timeline).loc["a3"]  # next day 00:20. 24h window starts 01-01 00:20: a1, a2
    assert a3["txn_count_24h"] == 2
    assert a3["amt_sum_24h"] == 50.0
    assert a3["txn_count_1h"] == 0
    assert a3["amt_to_card_mean_ratio"] == pytest.approx(40 / 20)  # mean of 10, 20, 30


def test_cards_are_isolated(timeline: pd.DataFrame) -> None:
    out = by_id(timeline)
    assert out.loc["b0", "txn_count_24h"] == 0
    assert out.loc["a1", "txn_count_24h"] == 1  # b0 at 00:10 is a different card


def test_future_rows_do_not_change_past_features(timeline: pd.DataFrame) -> None:
    """The core no-leakage property: adding later transactions changes nothing earlier."""
    full = by_id(timeline)
    past_only = by_id(timeline[timeline["trans_num"] != "a3"])
    pd.testing.assert_frame_equal(full.loc[past_only.index], past_only)


def test_input_order_does_not_matter(timeline: pd.DataFrame) -> None:
    shuffled = timeline.sample(frac=1, random_state=1)
    out = add_velocity(shuffled)
    assert list(out.index) == list(shuffled.index)  # original order is kept
    pd.testing.assert_frame_equal(out.sort_index(), add_velocity(timeline).sort_index())


def test_adds_all_history_features(timeline: pd.DataFrame) -> None:
    assert set(HISTORY_FEATURES) <= set(add_velocity(timeline).columns)


def test_rejects_duplicate_index(timeline: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="unique"):
        add_velocity(pd.concat([timeline, timeline]))
