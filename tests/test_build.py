import numpy as np
import pandas as pd
import pytest

from fraud.data.clean import clean
from fraud.features.build import ROW_FEATURES, FeatureBuilder, haversine_km


def test_haversine_one_degree_latitude() -> None:
    assert haversine_km(0, 0, 1, 0) == pytest.approx(111.19, abs=0.01)
    assert haversine_km(40, -80, 40, -80) == 0


def _one_row(time: str, dob: str = "2000-01-01", amt: float = 10.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trans_date_trans_time": [pd.Timestamp(time)],
            "dob": [pd.Timestamp(dob)],
            "amt": [amt],
            "lat": [0.0],
            "long": [0.0],
            "merch_lat": [1.0],
            "merch_long": [0.0],
        }
    )


@pytest.mark.parametrize(
    "time, expected",
    [
        ("2020-01-01 22:00", 1),
        ("2020-01-01 03:59", 1),
        ("2020-01-01 04:00", 0),
        ("2020-01-01 21:59", 0),
    ],
)
def test_is_night_boundaries(time: str, expected: int) -> None:
    assert FeatureBuilder().transform(_one_row(time))["is_night"].item() == expected


def test_row_feature_values() -> None:
    out = FeatureBuilder().transform(_one_row("2020-01-01 13:00", dob="2000-01-01", amt=99.0))
    row = out.iloc[0]
    assert row["hour"] == 13
    assert row["day_of_week"] == 2  # 2020-01-01 was a Wednesday
    assert row["age"] == pytest.approx(20.0, abs=0.01)
    assert row["distance_km"] == pytest.approx(111.19, abs=0.01)
    assert row["amt_log"] == pytest.approx(np.log1p(99.0))


def test_feature_builder_is_stateless_and_pure(raw_df: pd.DataFrame) -> None:
    df = clean(raw_df)
    before = df.copy()
    fb = FeatureBuilder()
    assert fb.fit(df) is fb
    out = fb.transform(df)
    pd.testing.assert_frame_equal(df, before)  # input not mutated
    assert set(ROW_FEATURES) <= set(out.columns)
    assert out[ROW_FEATURES].notna().all().all()


def test_missing_input_column_fails_loudly(raw_df: pd.DataFrame) -> None:
    with pytest.raises(KeyError, match="merch_lat"):
        FeatureBuilder().transform(clean(raw_df).drop(columns="merch_lat"))
