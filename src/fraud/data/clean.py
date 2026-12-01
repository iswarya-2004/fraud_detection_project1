"""Step 2.1: cleaning. Types, duplicates, missing values and outliers.

Decisions (details in docs/features.md):
- Types: timestamp and date of birth become datetimes.
- Columns: keep only the validated schema; names, street, city, zip, job, state and the
  shifted `unix_time` are dropped (PII or unusable, see data card K5).
- Duplicates: none exist (validated), but we drop duplicate `trans_num` defensively.
- Missing values: none exist; we fail loudly if that ever changes.
- Outliers: large amounts are kept. They are real purchases, not errors, and the
  model must see them. Linear models get log-amount instead.
- Merchant names: the generator prefixes every merchant with "fraud_" (data card K6);
  the prefix is removed so it can never be mistaken for a label signal.
"""

from __future__ import annotations

import pandas as pd

from fraud.data.validate import REQUIRED, TIME_COL, TIME_FORMAT

KEEP_COLUMNS: list[str] = list(REQUIRED)
MERCHANT_PREFIX = "fraud_"
DOB_FORMAT = "%Y-%m-%d"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of a validated raw (or interim) DataFrame."""
    extra = [c for c in ("split",) if c in df.columns]  # bookkeeping column, if present
    out = df[KEEP_COLUMNS + extra].copy()

    if not pd.api.types.is_datetime64_any_dtype(out[TIME_COL]):
        out[TIME_COL] = pd.to_datetime(out[TIME_COL], format=TIME_FORMAT)
    out["dob"] = pd.to_datetime(out["dob"], format=DOB_FORMAT)
    out["merchant"] = out["merchant"].str.removeprefix(MERCHANT_PREFIX)

    out = out.drop_duplicates(subset="trans_num", keep="first")

    nulls = out[KEEP_COLUMNS].isna().sum()
    if nulls.any():
        raise ValueError(f"Unexpected nulls after cleaning: {nulls[nulls > 0].to_dict()}")
    return out
