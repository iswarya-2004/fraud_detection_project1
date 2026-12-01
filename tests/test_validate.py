import pandas as pd
import pytest

from fraud.data.validate import SchemaError, validate_raw


def test_valid_data_passes_and_is_returned_unchanged(raw_df: pd.DataFrame) -> None:
    out = validate_raw(raw_df)
    pd.testing.assert_frame_equal(out, raw_df)


def test_missing_column_fails_and_names_it(raw_df: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="Missing columns: \\['amt'\\]"):
        validate_raw(raw_df.drop(columns="amt"))


def test_renamed_column_fails(raw_df: pd.DataFrame) -> None:
    with pytest.raises(SchemaError, match="is_fraud"):
        validate_raw(raw_df.rename(columns={"is_fraud": "label"}))


def test_negative_amount_fails(raw_df: pd.DataFrame) -> None:
    raw_df.loc[0, "amt"] = -1.0
    with pytest.raises(SchemaError, match="Negative amounts"):
        validate_raw(raw_df)


def test_non_binary_label_fails(raw_df: pd.DataFrame) -> None:
    raw_df.loc[0, "is_fraud"] = 2
    with pytest.raises(SchemaError, match="must be 0/1"):
        validate_raw(raw_df)


def test_wrong_dtype_fails(raw_df: pd.DataFrame) -> None:
    raw_df["amt"] = raw_df["amt"].astype(str)  # e.g. "$10.50" style corruption
    with pytest.raises(SchemaError, match="'amt' should be float"):
        validate_raw(raw_df)


def test_nulls_fail(raw_df: pd.DataFrame) -> None:
    raw_df["merchant"] = raw_df["merchant"].astype(object)
    raw_df.loc[1, "merchant"] = None
    with pytest.raises(SchemaError, match="'merchant' has 1 null"):
        validate_raw(raw_df)


def test_duplicate_transaction_id_fails(raw_df: pd.DataFrame) -> None:
    raw_df.loc[1, "trans_num"] = raw_df.loc[0, "trans_num"]
    with pytest.raises(SchemaError, match="duplicates"):
        validate_raw(raw_df)


def test_bad_timestamp_fails(raw_df: pd.DataFrame) -> None:
    raw_df.loc[0, "trans_date_trans_time"] = "01/01/2019 10:00"
    with pytest.raises(SchemaError, match="not in format"):
        validate_raw(raw_df)


def test_all_problems_reported_together(raw_df: pd.DataFrame) -> None:
    raw_df.loc[0, "amt"] = -5.0
    raw_df.loc[1, "is_fraud"] = 7
    with pytest.raises(SchemaError) as exc:
        validate_raw(raw_df)
    assert "Negative amounts" in str(exc.value)
    assert "must be 0/1" in str(exc.value)
