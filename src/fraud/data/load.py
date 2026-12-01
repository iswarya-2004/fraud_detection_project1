"""Load the raw Sparkov CSV files: verify checksums, validate schema, parse timestamps.

Run as a script to check the downloaded files:

    python -m fraud.data.load
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from fraud.data.validate import TIME_COL, TIME_FORMAT, validate_raw

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# SHA-256 of each file from `kaggle datasets download -d kartik2112/fraud-detection`
# (downloaded 2026-12-01). Mirrored in docs/data_card.md.
RAW_FILES: dict[str, str] = {
    "fraudTrain.csv": "fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d",
    "fraudTest.csv": "12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0",
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks to keep memory low."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(raw_dir: Path = RAW_DIR, expected: dict[str, str] = RAW_FILES) -> None:
    """Raise if any expected raw file is missing or its checksum differs."""
    problems = []
    for name, want in expected.items():
        path = raw_dir / name
        if not path.exists():
            problems.append(f"{name}: missing (run the download command in docs/data_card.md)")
            continue
        got = sha256_file(path)
        if got != want:
            problems.append(f"{name}: SHA-256 mismatch (expected {want}, got {got})")
    if problems:
        raise RuntimeError("Raw data check failed:\n- " + "\n- ".join(problems))


def load_raw(raw_dir: Path = RAW_DIR, verify: bool = True) -> pd.DataFrame:
    """Load, validate and combine all raw files, sorted by transaction time.

    The Kaggle "train"/"test" files are just two consecutive time periods; we combine
    them and make our own time-based split in `fraud.data.split`.
    """
    if verify:
        verify_checksums(raw_dir)
    frames = []
    for name in RAW_FILES:
        # index_col=0 drops the unnamed row-number column saved by the dataset author.
        df = pd.read_csv(raw_dir / name, index_col=0)
        frames.append(validate_raw(df))
    df = pd.concat(frames, ignore_index=True)
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], format=TIME_FORMAT)
    return df.sort_values([TIME_COL, "trans_num"], kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    verify_checksums()
    print("Checksums OK")
    data = load_raw(verify=False)
    print(
        f"Loaded {len(data):,} rows | fraud rate {data['is_fraud'].mean():.4%} | "
        f"{data[TIME_COL].min()} -> {data[TIME_COL].max()}"
    )
