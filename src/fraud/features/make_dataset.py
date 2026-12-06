"""Build model-ready split files: clean + point-in-time history features.

    python -m fraud.features.make_dataset

Reads  data/interim/{train,valid,test}.parquet   (from `python -m fraud.data.split`)
Writes data/processed/{train,valid,test}.parquet (same rows, cleaned + HISTORY_FEATURES)

Row-level features (hour, age, distance, ...) are *not* stored: FeatureBuilder computes
them inside the model pipeline, so training and serving share one code path.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

from fraud.data.clean import clean
from fraud.data.load import PROJECT_ROOT
from fraud.data.split import INTERIM_DIR
from fraud.data.validate import LABEL_COL, TIME_COL
from fraud.features.build import ROW_FEATURES, add_row_features
from fraud.features.velocity import HISTORY_FEATURES, add_velocity

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SPLITS = ("train", "valid", "test")


def build(interim_dir: Path = INTERIM_DIR) -> dict[str, pd.DataFrame]:
    return build_from_splits({s: pd.read_parquet(interim_dir / f"{s}.parquet") for s in SPLITS})


def build_from_splits(splits: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Clean + history features for time-split raw frames (also used by the CI quality gate)."""
    parts = [splits[s].assign(split=s) for s in SPLITS]
    df = pd.concat(parts, ignore_index=True)
    df = add_velocity(clean(df))  # history from the full timeline, past rows only
    return {
        s: df[df["split"] == s].drop(columns="split").sort_values(TIME_COL).reset_index(drop=True)
        for s in SPLITS
    }


def signal_report(train: pd.DataFrame) -> pd.DataFrame:
    """Univariate check on TRAIN only: class medians and single-feature PR-AUC.

    PR-AUC is computed in the better direction (feature or its negative); the random
    baseline equals the fraud rate. This is a sanity check, not feature selection.
    """
    df = add_row_features(train)
    y = df[LABEL_COL]
    rows = []
    for col in ROW_FEATURES + HISTORY_FEATURES:
        x = df[col].fillna(df[col].median())
        ap = max(average_precision_score(y, x), average_precision_score(y, -x))
        rows.append(
            {
                "feature": col,
                "median_legit": df.loc[y == 0, col].median(),
                "median_fraud": df.loc[y == 1, col].median(),
                "pr_auc": ap,
                "lift_vs_random": ap / y.mean(),
            }
        )
    return pd.DataFrame(rows).set_index("feature").sort_values("pr_auc", ascending=False)


def main(out_dir: Path = PROCESSED_DIR) -> None:
    splits = build()
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        print(
            f"{name:>5}: {len(part):>9,} rows, {part.shape[1]} columns -> {out_dir / name}.parquet"
        )

    with pd.option_context(
        "display.width", 200, "display.max_columns", None, "display.float_format", "{:,.4f}".format
    ):
        print(f"\nSignal check on TRAIN (random PR-AUC = {splits['train'][LABEL_COL].mean():.4f}):")
        print(signal_report(splits["train"]))


if __name__ == "__main__":
    main()
