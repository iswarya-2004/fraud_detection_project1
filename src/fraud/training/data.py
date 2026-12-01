"""Load the processed splits as (X, y)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from fraud.data.validate import LABEL_COL, TIME_COL
from fraud.features.make_dataset import PROCESSED_DIR

SPLITS = ("train", "valid", "test")


def load_xy(split: str, processed_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for one split, sorted by time.

    X keeps every column except the label. The model pipeline's allow-list decides which
    columns become features, so IDs and raw fields in X never reach the model.
    Sorting by time matters for TimeSeriesSplit, which assumes row order = time order.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    df = pd.read_parquet(processed_dir / f"{split}.parquet")
    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    return df.drop(columns=LABEL_COL), df[LABEL_COL]
