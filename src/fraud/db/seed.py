"""Load historical transactions into the `transactions` table as card history.

Without history every card looks brand new to the API, and the velocity features are
all "first transaction" defaults. Seeding the processed dataset gives each of the 999
cards its real past, so a new transaction for a known card is scored as it would be in
production.

    python -m fraud.db.seed                    # all splits (1.85M rows, a few minutes)
    python -m fraud.db.seed --splits train     # just the training period

Card numbers are hashed with CARD_HASH_SALT exactly as the API hashes them. Only the
history columns are stored (no payload). Refuses to run on a non-empty table.
"""

from __future__ import annotations

import argparse
import time
import uuid

import pandas as pd
from sqlalchemy import func, insert, select

from fraud.data.validate import TIME_COL
from fraud.db.models import Transaction
from fraud.db.session import make_engine
from fraud.features.make_dataset import PROCESSED_DIR
from fraud.serving.features import hash_card
from fraud.settings import get_settings

CHUNK_ROWS = 50_000


def seed(splits: list[str], chunk_rows: int = CHUNK_ROWS) -> int:
    settings = get_settings()
    salt = settings.card_hash_salt.get_secret_value()
    # Bulk loading takes longer than the API's request-path statement timeout.
    engine = make_engine(settings.database_url, statement_timeout_ms=600_000)

    with engine.connect() as conn:
        existing = conn.execute(select(func.count()).select_from(Transaction)).scalar_one()
    if existing:
        raise SystemExit(f"transactions already has {existing:,} rows; refusing to seed twice")

    cols = [TIME_COL, "cc_num", "amt", "merchant", "category"]
    df = pd.concat(
        [pd.read_parquet(PROCESSED_DIR / f"{s}.parquet", columns=cols) for s in splits],
        ignore_index=True,
    )
    hashes = {c: hash_card(str(c), salt) for c in df["cc_num"].unique()}
    rows = pd.DataFrame(
        {
            "id": [uuid.uuid4() for _ in range(len(df))],
            "cc_num_hash": df["cc_num"].map(hashes),
            "trans_time": df[TIME_COL].dt.to_pydatetime(),
            "amount": df["amt"].round(2),
            "merchant": df["merchant"],
            "category": df["category"],
        }
    )

    start = time.perf_counter()
    with engine.begin() as conn:
        for i in range(0, len(rows), chunk_rows):
            chunk = rows.iloc[i : i + chunk_rows].to_dict("records")
            conn.execute(insert(Transaction), chunk)
            print(f"  {min(i + chunk_rows, len(rows)):>9,} / {len(rows):,} rows")
    elapsed = time.perf_counter() - start
    print(f"Seeded {len(rows):,} rows for {len(hashes)} cards in {elapsed:.0f}s")
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    splits = ["train", "valid", "test"]
    parser.add_argument("--splits", nargs="+", default=splits, choices=splits)
    args = parser.parse_args()
    seed(args.splits)


if __name__ == "__main__":
    main()
