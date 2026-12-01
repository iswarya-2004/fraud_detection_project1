import pandas as pd

from fraud.data.clean import KEEP_COLUMNS, clean


def test_strips_generator_prefix_from_merchant(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df)
    assert not out["merchant"].str.startswith("fraud_").any()
    assert out["merchant"].iloc[0] == "A"


def test_parses_dates(raw_df: pd.DataFrame) -> None:
    out = clean(raw_df)
    assert pd.api.types.is_datetime64_any_dtype(out["trans_date_trans_time"])
    assert pd.api.types.is_datetime64_any_dtype(out["dob"])


def test_drops_pii_and_unusable_columns(raw_df: pd.DataFrame) -> None:
    raw_df = raw_df.assign(first="Jane", street="1 Main St", unix_time=0)
    out = clean(raw_df)
    assert list(out.columns) == KEEP_COLUMNS
    assert not {"first", "street", "unix_time"} & set(out.columns)


def test_drops_duplicate_transactions(raw_df: pd.DataFrame) -> None:
    doubled = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    assert len(clean(doubled)) == len(raw_df)


def test_keeps_large_amounts(raw_df: pd.DataFrame) -> None:
    raw_df.loc[0, "amt"] = 25_000.0  # outlier, but a real purchase: must not be removed
    assert clean(raw_df)["amt"].max() == 25_000.0


def test_does_not_mutate_input(raw_df: pd.DataFrame) -> None:
    before = raw_df.copy()
    clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)
