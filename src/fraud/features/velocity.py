"""Step 2.3: point-in-time history (velocity) features, computed per card.

The rule: a transaction's features may use only that card's *earlier* transactions.
Never the current one (for the counts and sums), and never anything later.

- Rolling windows use ``closed="left"``: the window [t - w, t) ends just *before* the
  current transaction, so the current row is excluded.
- The expanding mean uses a cumulative sum *minus the current amount*, so it averages
  previous transactions only.

These features are computed on the full chronological dataset **before** the
train/valid/test files are written. That is not leakage: each row still sees only its
own past, exactly what the API will see when it looks up the card's history in the
database at prediction time. It also gives the first validation rows the train-period
history they would have in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.data.validate import TIME_COL

CARD_COL = "cc_num"

HISTORY_FEATURES: list[str] = [
    "txn_count_1h",
    "txn_count_24h",
    "amt_sum_24h",
    "amt_to_card_mean_ratio",
    "hours_since_prev_txn",
]


def _rolling_past(sorted_df: pd.DataFrame, window: str, how: str) -> np.ndarray:
    """Per-card rolling `how` ("count" or "sum") of `amt` over [t - window, t)."""
    rolled = getattr(
        sorted_df.groupby(CARD_COL, sort=True).rolling(window, on=TIME_COL, closed="left")["amt"],
        how,
    )()
    # groupby().rolling() returns rows grouped by card, in each card's time order. Because
    # sorted_df is sorted the same way, positions line up. Verify instead of assuming.
    keys = rolled.index.to_frame(index=False)
    if not (
        np.array_equal(keys[CARD_COL].to_numpy(), sorted_df[CARD_COL].to_numpy())
        and np.array_equal(keys[TIME_COL].to_numpy(), sorted_df[TIME_COL].to_numpy())
    ):
        raise AssertionError("Rolling result is not aligned with the sorted frame")
    return rolled.fillna(0).to_numpy()


# Columns of the optional `prior` frame (one row per card, indexed by card).
PRIOR_COLUMNS = ["prior_count", "prior_sum", "prior_last_time"]


def add_velocity(df: pd.DataFrame, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return a copy of `df` with HISTORY_FEATURES added, in the original row order.

    Required columns: cc_num, trans_date_trans_time (datetime), amt, trans_num.

    `prior` (used by the API) summarises each card's transactions that are OLDER than
    every row in `df`: their count, the sum of their amounts and the latest timestamp.
    It lets the API load only the last 24 hours of a card's history instead of all of
    it, while computing exactly the same values. Training passes nothing: then `df`
    holds the full history and the prior is zero.
    """
    if not df.index.is_unique:
        raise ValueError("Input index must be unique")

    # Sort by card, then time; trans_num breaks ties so the order is deterministic.
    out = df.sort_values([CARD_COL, TIME_COL, "trans_num"], kind="stable")
    g = out.groupby(CARD_COL, sort=False)

    out["txn_count_1h"] = _rolling_past(out, "1h", "count").astype("int64")
    out["txn_count_24h"] = _rolling_past(out, "24h", "count").astype("int64")
    out["amt_sum_24h"] = _rolling_past(out, "24h", "sum")

    if prior is None:
        base_count, base_sum, base_last = 0, 0.0, pd.NaT
    else:
        card_prior = prior.reindex(out[CARD_COL].to_numpy())
        base_count = card_prior["prior_count"].astype(float).fillna(0).to_numpy()
        base_sum = card_prior["prior_sum"].astype(float).fillna(0.0).to_numpy()
        base_last = pd.to_datetime(card_prior["prior_last_time"]).to_numpy()

    # Mean of the card's previous amounts = (running total - current amount) / previous count.
    n_prev = g.cumcount() + base_count
    prev_total = g["amt"].cumsum() - out["amt"] + base_sum
    prev_mean = prev_total / n_prev.where(n_prev > 0)
    # First transaction of a card has no history: ratio 1.0 means "typical for this card".
    out["amt_to_card_mean_ratio"] = (out["amt"] / prev_mean).fillna(1.0)

    # NaN for a card's first transaction; imputed inside the model pipeline (fit on train).
    previous_time = g[TIME_COL].shift(1)
    if prior is not None:  # first row of a card in `df`: previous = latest prior transaction
        previous_time = previous_time.fillna(pd.Series(base_last, index=out.index))
    out["hours_since_prev_txn"] = (out[TIME_COL] - previous_time).dt.total_seconds() / 3600

    return out.loc[df.index]
