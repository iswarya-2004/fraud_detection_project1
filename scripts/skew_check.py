"""Phase 10 game day, scenario 10: training/serving skew check.

    python scripts/skew_check.py --since 2021-01-04 --until 2021-01-18

Takes transactions the API scored during a replay (scripts/replay_traffic.py), finds the
same transactions in the offline dataset, computes the features the OFFLINE way (the
training code: data/processed + FeatureBuilder) and compares them, feature by feature,
with what the API stored in predictions.features.

Skew = the same transaction gets different feature values in training and in serving.
The model then sees inputs it was never trained on, silently. Typical causes: a feature
re-implemented in the serving path, a time-zone or rounding difference, a history window
computed over different data.

What must match, and what cannot in a replay (so a mismatch there is NOT a bug):
- row features (amt, category, hour, is_night, age): every row.
- 24-hour window features: rows after the first 24 h of the replay. Before that, the
  stored history has a gap (seeded history ends 2020-12-31, the shifted replay starts
  later), while offline history is complete.
- hours_since_prev_txn: each card's 2nd+ replayed transaction (the first one's previous
  transaction is a seeded row, at its ORIGINAL date).
- amt_to_card_mean_ratio: not comparable. The seeded history contains the ORIGINAL copies
  of the replayed transactions (same card, months earlier), so the API's card mean
  includes "future" rows that the offline mean never sees.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import select

from fraud.data.validate import TIME_COL
from fraud.db.models import Prediction, Transaction
from fraud.db.session import make_engine, make_session_factory
from fraud.features.build import FeatureBuilder
from fraud.features.make_dataset import PROCESSED_DIR
from fraud.settings import DatabaseSettings

SHIFT = pd.Timedelta(weeks=13)  # same as scripts/replay_traffic.py
ROW = ["amt", "category", "hour", "is_night", "age"]
WINDOW_24H = ["txn_count_24h", "amt_sum_24h"]
PREV = ["hours_since_prev_txn"]
NOT_COMPARABLE = ["amt_to_card_mean_ratio"]


def served(since: datetime, until: datetime) -> pd.DataFrame:
    """Every stored transaction from 24 h before `since` to `until` (the history the API
    could see), with the served features where the API scored it (else NaN)."""
    engine = make_engine(DatabaseSettings().database_url, 120_000)
    stmt = (
        select(
            Transaction.trans_time,
            Transaction.amount,
            Transaction.merchant,
            Transaction.cc_num_hash,
            Prediction.features,
        )
        .outerjoin(Prediction, Prediction.transaction_id == Transaction.id)
        .where(
            Transaction.trans_time >= since - timedelta(hours=24),
            Transaction.trans_time < until,
        )
    )
    with make_session_factory(engine)() as s:
        rows = s.execute(stmt).all()
    engine.dispose()
    cols = ["trans_time", "amount", "merchant", "card_hash", "features"]
    df = pd.DataFrame(rows, columns=cols)
    feats = pd.json_normalize([f or {} for f in df["features"]])
    return pd.concat([df.drop(columns="features"), feats], axis=1)


def offline(since: datetime, until: datetime) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    df[TIME_COL] = pd.to_datetime(df[TIME_COL]) + SHIFT  # the replay's clock
    df = df[(df[TIME_COL] >= since - timedelta(hours=24)) & (df[TIME_COL] < until)]
    out = FeatureBuilder().fit(df).transform(df)
    out = out.rename(columns={TIME_COL: "trans_time"})
    out["amount"] = out["amt"].round(2)
    return out


def _equal(a: pd.Series, b: pd.Series) -> pd.Series:
    numeric = pd.api.types.is_numeric_dtype
    if not (numeric(a) and numeric(b)):  # pandas 3 text is dtype "str", not object
        return a.astype(str) == b.astype(str)
    a, b = a.astype(float), b.astype(float)
    return pd.Series(np.isclose(a, b, rtol=1e-4, atol=1e-3) | (a.isna() & b.isna()), a.index)


KEY = ["trans_time", "amount", "merchant"]


def foreign_cards(stored: pd.DataFrame, o: pd.DataFrame, since: datetime) -> tuple[set, int]:
    """Cards with stored history rows that the offline data does not have.

    The replay window should hold only replayed copies of test transactions. Rows from
    other sources (demo traffic, smoke tests, load tests) are extra history for their
    card: its velocity features then differ from offline for a DATA reason, not a code one.
    Seeded rows (original dates, before the shifted window) are not in this window.
    """
    keys = set(map(tuple, o[KEY].itertuples(index=False)))
    extra = ~pd.Series([tuple(k) in keys for k in stored[KEY].itertuples(index=False)])
    return set(stored.loc[extra.to_numpy(), "card_hash"]), int(extra.sum())


def compare(stored: pd.DataFrame, o: pd.DataFrame, since: datetime) -> dict:
    cards_with_extra, n_extra = foreign_cards(stored, o, since)
    s = stored[(stored["trans_time"] >= pd.Timestamp(since)) & stored["amt"].notna()]
    o = o[o["trans_time"] >= pd.Timestamp(since)]
    s = s.drop_duplicates(KEY, keep=False)  # e.g. the same request sent twice
    o = o.drop_duplicates(KEY, keep=False)
    m = s.merge(o, on=KEY, suffixes=("_served", "_offline"))
    m = m.sort_values("trans_time")
    clean = ~m["card_hash"].isin(cards_with_extra)
    after_24h = m["trans_time"] >= pd.Timestamp(since) + pd.Timedelta(hours=24)
    card_seen = m.groupby("cc_num").cumcount() > 0  # card's 2nd+ replayed transaction

    subsets = {f: ("all rows", slice(None)) for f in ROW}
    subsets |= {f: ("after the first 24 h", after_24h) for f in WINDOW_24H}
    subsets |= {f: ("card's 2nd+ replayed transaction", card_seen) for f in PREV}
    subsets |= {
        f: ("all rows (not comparable, see docstring)", slice(None)) for f in NOT_COMPARABLE
    }

    features = {}
    for f, (where, mask) in subsets.items():
        part = m.loc[mask]
        eq = _equal(part[f"{f}_served"], part[f"{f}_offline"])
        bad = part.loc[~eq, ["trans_time", f"{f}_served", f"{f}_offline"]].head(3)
        on_clean = eq[clean.loc[part.index]]
        features[f] = {
            "compared_on": where,
            "rows": int(len(part)),
            # counts, not only rounded shares: 1 row in 25,000 rounds to a share of 0.0
            "mismatch_rows": int((~eq).sum()),
            "mismatch_rows_clean_cards": int((~on_clean).sum()),
            "mismatch_share": round(float((~eq).mean()), 4) if len(part) else None,
            "rows_clean_cards": int(len(on_clean)),
            "mismatch_share_clean_cards": round(float((~on_clean).mean()), 4)
            if len(on_clean)
            else None,
            "examples": json.loads(bad.to_json(orient="records", date_format="iso")),
        }
    must_match = [f for f in features if f not in NOT_COMPARABLE]
    return {
        "served_rows": len(s),
        "matched_rows": len(m),
        "stored_rows_without_offline_twin": n_extra,
        "cards_with_such_rows": len(cards_with_extra),
        "features": features,
        "skew_found": [f for f in must_match if features[f]["mismatch_rows_clean_cards"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare served and offline features")
    parser.add_argument("--since", type=datetime.fromisoformat, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat, required=True)
    parser.add_argument("--out", type=Path, default=Path("reports/skew_check.json"))
    args = parser.parse_args()
    report = compare(served(args.since, args.until), offline(args.since, args.until), args.since)
    report["window"] = [args.since.isoformat(), args.until.isoformat()]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"served {report['served_rows']:,}, matched offline {report['matched_rows']:,}")
    print(
        f"stored rows with no offline twin (extra history): "
        f"{report['stored_rows_without_offline_twin']:,} on {report['cards_with_such_rows']} cards"
    )
    for f, r in report["features"].items():
        print(
            f"  {f:24s} mismatch {r['mismatch_rows']:5,} of {r['rows']:6,}; "
            f"on clean cards {r['mismatch_rows_clean_cards']:4,} of {r['rows_clean_cards']:,}"
        )
    print("SKEW in:", report["skew_found"] or "none of the features that must match")
    return 1 if report["skew_found"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
