import pandas as pd
import pytest

from fraud.data.split import TimeSplit, check_no_time_overlap, summarize, time_split

TIME = "trans_date_trans_time"


def make_df(n: int = 100) -> pd.DataFrame:
    times = pd.date_range("2019-01-01", periods=n, freq="h")
    df = pd.DataFrame(
        {
            TIME: times,
            "cc_num": [i % 7 for i in range(n)],
            "is_fraud": [1 if i % 10 == 0 else 0 for i in range(n)],
        }
    )
    return df.sample(frac=1, random_state=0)  # shuffled: split must not rely on input order


def test_fractions_follow_time_order() -> None:
    split = time_split(make_df(100))
    assert (len(split.train), len(split.valid), len(split.test)) == (70, 15, 15)
    assert split.train[TIME].max() < split.valid[TIME].min()
    assert split.valid[TIME].max() < split.test[TIME].min()


def test_no_rows_lost_or_duplicated() -> None:
    df = make_df(101)
    split = time_split(df)
    combined = pd.concat([split.train, split.valid, split.test])
    assert len(combined) == len(df)
    assert combined[TIME].is_unique


def test_ties_at_boundary_stay_together() -> None:
    times = pd.to_datetime(["2019-01-01"] * 8 + ["2019-01-02"] * 2 + ["2019-01-03"] * 2)
    df = pd.DataFrame({TIME: times, "cc_num": 1, "is_fraud": 0})
    split = time_split(df)
    # The 70% cut lands inside the block of 8 equal timestamps: the whole block goes to train.
    assert len(split.train) == 8
    check_no_time_overlap(split)


def test_overlap_is_detected() -> None:
    df = make_df(10).sort_values(TIME)
    bad = TimeSplit(train=df.iloc[:6], valid=df.iloc[5:8], test=df.iloc[8:])
    with pytest.raises(AssertionError, match="overlap"):
        check_no_time_overlap(bad)


@pytest.mark.parametrize("train_frac, valid_frac", [(0.0, 0.15), (0.9, 0.2), (0.7, 1.0)])
def test_invalid_fractions_rejected(train_frac: float, valid_frac: float) -> None:
    with pytest.raises(ValueError, match="Fractions"):
        time_split(make_df(), train_frac=train_frac, valid_frac=valid_frac)


def test_summary_reports_fraud_rate() -> None:
    summary = summarize(time_split(make_df(100)))
    assert list(summary.index) == ["train", "valid", "test"]
    assert summary["rows"].sum() == 100
    assert summary["fraud"].sum() == 10
