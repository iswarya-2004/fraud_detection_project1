"""Step 9.2: build the drift REFERENCE: what "normal" looked like when the model shipped.

    python -m fraud.monitoring.reference            # -> data/reference/reference.parquet

A fixed random sample of the VALIDATION period, with the champion's feature values and
risk scores. Why validation and not training data:

- the model's scores on its own training rows are too optimistic (trees partly memorise
  them), so they are a poor reference for "normal" scores; validation rows were never
  trained on;
- it is the period the threshold was chosen on, so its flag rate is the one the review
  team was sized for.

The reference belongs to ONE model version (stored in the file's metadata): after a new
champion is promoted, rebuild it. The drift job warns when the versions differ.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from fraud.data.load import PROJECT_ROOT
from fraud.data.validate import TIME_COL
from fraud.features.make_dataset import PROCESSED_DIR
from fraud.features.pipeline import CATEGORICAL_FEATURES
from fraud.serving.model import ModelBundle

DEFAULT_PATH = PROJECT_ROOT / "data" / "reference" / "reference.parquet"
DEFAULT_ROWS = 50_000
SCORE_COL = "score"
_META_KEY = b"fraud_reference"


def build_reference(
    bundle: ModelBundle, frame: pd.DataFrame, n: int = DEFAULT_ROWS, seed: int = 0
) -> tuple[pd.DataFrame, dict]:
    """Sample `n` rows of a processed split; return (features + score, metadata)."""
    sample = frame.sample(min(n, len(frame)), random_state=seed)
    X = sample.reindex(columns=bundle.input_columns)
    readable = bundle.pipeline.steps[0][1].transform(X)  # the FeatureBuilder step
    out = readable[bundle.feature_columns].reset_index(drop=True)
    out[SCORE_COL] = bundle.pipeline.predict_proba(X)[:, 1]
    times = pd.to_datetime(sample[TIME_COL])
    meta = {
        "model_name": bundle.name,
        "model_version": bundle.version,
        "threshold": bundle.threshold,
        "features": list(bundle.feature_columns),
        "categorical": [c for c in bundle.feature_columns if c in CATEGORICAL_FEATURES],
        "rows": len(out),
        "period": [times.min().isoformat(), times.max().isoformat()],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return out, meta


def save_reference(df: pd.DataFrame, meta: dict, path: Path) -> None:
    """Parquet with the metadata inside the file, so the two can never be separated."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _META_KEY: json.dumps(meta).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def load_reference(path: Path) -> tuple[pd.DataFrame, dict]:
    table = pq.read_table(path)
    meta = (table.schema.metadata or {}).get(_META_KEY)
    if meta is None:
        raise ValueError(f"{path} is not a drift reference (no metadata)")
    return table.to_pandas(), json.loads(meta)


def main(argv: list[str] | None = None) -> int:
    from fraud.serving.model import load_champion
    from fraud.settings import CHAMPION_ALIAS, DEFAULT_TRACKING_URI, MODEL_NAME

    parser = argparse.ArgumentParser(description="Build the drift reference set")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--out", type=Path, default=DEFAULT_PATH)
    args = parser.parse_args(argv)

    bundle = load_champion(
        SimpleNamespace(
            mlflow_tracking_uri=args.tracking_uri,
            model_name=MODEL_NAME,
            model_alias=CHAMPION_ALIAS,
            block_threshold=1.0,  # not used here; decisions are not needed
        )
    )
    frame = pd.read_parquet(PROCESSED_DIR / f"{args.split}.parquet")
    df, meta = build_reference(bundle, frame, args.rows)
    meta["split"] = args.split
    save_reference(df, meta, args.out)
    print(
        f"Reference: {meta['rows']:,} rows of {args.split} ({meta['period'][0]} .. "
        f"{meta['period'][1]}), model v{meta['model_version']}, "
        f"{len(meta['features'])} features -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
