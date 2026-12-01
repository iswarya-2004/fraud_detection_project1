"""Time-based train / validation / test split.

Why not a random split? A random split puts a card's *later* transactions in training
and its *earlier* ones in test, so the model learns from the future and offline scores
look better than production. Splitting by time mimics deployment: train on the past,
evaluate on the future.

Run as a script to build the split files in data/interim/:

    python -m fraud.data.split
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fraud.data.load import PROJECT_ROOT, load_raw
from fraud.data.validate import LABEL_COL, TIME_COL

INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def items(self) -> list[tuple[str, pd.DataFrame]]:
        return [("train", self.train), ("valid", self.valid), ("test", self.test)]


def time_split(
    df: pd.DataFrame,
    time_col: str = TIME_COL,
    train_frac: float = 0.70,
    valid_frac: float = 0.15,
) -> TimeSplit:
    """Split rows into oldest `train_frac`, next `valid_frac`, newest remainder.

    Cut-offs are timestamps, so rows sharing a timestamp never straddle two sets.
    That means the final fractions can differ very slightly from the targets.
    """
    if not (0 < train_frac < 1 and 0 < valid_frac < 1 and train_frac + valid_frac < 1):
        raise ValueError("Fractions must be in (0, 1) and train_frac + valid_frac < 1")
    if len(df) < 3:
        raise ValueError("Need at least 3 rows to make three splits")

    times = df[time_col].sort_values(kind="stable").reset_index(drop=True)
    n = len(times)
    cut_train = times.iloc[max(int(n * train_frac) - 1, 0)]
    cut_valid = times.iloc[max(int(n * (train_frac + valid_frac)) - 1, 0)]

    ordered = df.sort_values(time_col, kind="stable")
    t = ordered[time_col]
    split = TimeSplit(
        train=ordered[t <= cut_train].reset_index(drop=True),
        valid=ordered[(t > cut_train) & (t <= cut_valid)].reset_index(drop=True),
        test=ordered[t > cut_valid].reset_index(drop=True),
    )
    for name, part in split.items():
        if part.empty:
            raise ValueError(f"'{name}' split is empty; too few distinct timestamps")
    check_no_time_overlap(split, time_col)
    return split


def check_no_time_overlap(split: TimeSplit, time_col: str = TIME_COL) -> None:
    """Raise if any validation/test row is not strictly later than every earlier-set row."""
    if not split.train[time_col].max() < split.valid[time_col].min():
        raise AssertionError("Train and validation overlap in time")
    if not split.valid[time_col].max() < split.test[time_col].min():
        raise AssertionError("Validation and test overlap in time")


def summarize(split: TimeSplit, time_col: str = TIME_COL) -> pd.DataFrame:
    """One row per split: size, share, date range, fraud count and rate."""
    total = sum(len(part) for _, part in split.items())
    rows = []
    for name, part in split.items():
        rows.append(
            {
                "split": name,
                "rows": len(part),
                "share": len(part) / total,
                "start": part[time_col].min(),
                "end": part[time_col].max(),
                "fraud": int(part[LABEL_COL].sum()),
                "fraud_rate": part[LABEL_COL].mean(),
                "cards": part["cc_num"].nunique(),
            }
        )
    return pd.DataFrame(rows).set_index("split")


def main(out_dir: Path = INTERIM_DIR) -> None:
    split = time_split(load_raw())
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in split.items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
    with pd.option_context(
        "display.width", 200, "display.max_columns", None, "display.float_format", "{:.4f}".format
    ):
        print(summarize(split))
    print(f"Wrote train/valid/test parquet files to {out_dir}")


if __name__ == "__main__":
    main()
