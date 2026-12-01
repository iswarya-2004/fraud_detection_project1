"""Schema validation for the raw Sparkov transaction files.

The goal is to fail loudly *at load time* if a column is renamed, missing, has the wrong
type or contains impossible values, instead of failing silently later in training.
"""

from __future__ import annotations

import pandas as pd
from pandas.api import types as ptypes

TIME_COL = "trans_date_trans_time"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
LABEL_COL = "is_fraud"

# Column -> expected *kind* of dtype. We check kinds, not exact dtype strings, because
# pandas 3 reads text as the new `str` dtype while pandas 2 used `object`.
REQUIRED: dict[str, str] = {
    TIME_COL: "string",
    "cc_num": "integer",
    "merchant": "string",
    "category": "string",
    "amt": "float",
    "gender": "string",
    "city_pop": "integer",
    "lat": "float",
    "long": "float",
    "merch_lat": "float",
    "merch_long": "float",
    "dob": "string",
    "trans_num": "string",
    LABEL_COL: "integer",
}

_KIND_CHECKS = {
    "string": ptypes.is_string_dtype,
    "integer": ptypes.is_integer_dtype,
    "float": ptypes.is_float_dtype,
}


class SchemaError(ValueError):
    """Raised when raw data does not match the expected schema."""


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Validate a raw transactions DataFrame and return it unchanged.

    All problems are collected and reported together, so one run shows everything
    that is wrong instead of stopping at the first issue.

    Raises:
        SchemaError: if any required column is missing or any check fails.
    """
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        # Later checks depend on these columns, so stop here.
        raise SchemaError(f"Missing columns: {missing}")

    problems: list[str] = []

    for col, kind in REQUIRED.items():
        if not _KIND_CHECKS[kind](df[col]):
            problems.append(f"Column '{col}' should be {kind}, got {df[col].dtype}")

    null_counts = df[list(REQUIRED)].isna().sum()
    for col, n in null_counts[null_counts > 0].items():
        problems.append(f"Column '{col}' has {n} null values")

    if ptypes.is_numeric_dtype(df["amt"]) and (df["amt"] < 0).any():
        problems.append("Negative amounts found in 'amt'")

    labels = set(df[LABEL_COL].dropna().unique())
    if not labels <= {0, 1}:
        problems.append(f"Label '{LABEL_COL}' must be 0/1, found {sorted(labels)}")

    n_dup = int(df["trans_num"].duplicated().sum())
    if n_dup:
        problems.append(f"'trans_num' must be unique, found {n_dup} duplicates")

    parsed = pd.to_datetime(df[TIME_COL], format=TIME_FORMAT, errors="coerce")
    n_bad_time = int((parsed.isna() & df[TIME_COL].notna()).sum())
    if n_bad_time:
        problems.append(f"'{TIME_COL}' has {n_bad_time} values not in format {TIME_FORMAT}")

    if problems:
        raise SchemaError("Raw data failed validation:\n- " + "\n- ".join(problems))
    return df
