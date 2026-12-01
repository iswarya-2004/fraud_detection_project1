"""Turn API requests into the exact frame the model was trained on (leakage rule L9).

Train/serve parity is enforced by reusing the training code, not re-implementing it:
history features come from the same ``add_velocity`` function used in Phase 2, run on
the card's stored history plus the new transaction(s). Row features come from the
``FeatureBuilder`` step inside the saved pipeline.
"""

from __future__ import annotations

import hashlib
import hmac
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import pandas as pd

from fraud.data.validate import TIME_COL
from fraud.features.velocity import CARD_COL, HISTORY_FEATURES, PRIOR_COLUMNS, add_velocity

# add_velocity breaks timestamp ties with trans_num. These prefixes make every stored
# transaction sort before a new one with the same timestamp, so the new transaction
# counts it as "earlier", as it really was.
HISTORY_PREFIX = "0-"
NEW_PREFIX = "1-"

REQUEST_COLUMNS = [
    TIME_COL,
    CARD_COL,
    "merchant",
    "category",
    "amt",
    "lat",
    "long",
    "merch_lat",
    "merch_long",
    "dob",
    "trans_num",
]
# Every column the serving path can supply to the model.
SUPPLIED_COLUMNS = frozenset(REQUEST_COLUMNS + HISTORY_FEATURES)


@dataclass(frozen=True)
class IncomingTransaction:
    """One validated transaction, already identified and with the card hashed."""

    transaction_id: uuid.UUID
    card_hash: str
    trans_time: datetime
    amount: float
    merchant: str
    category: str
    lat: float
    long: float
    merch_lat: float
    merch_long: float
    dob: date


def hash_card(cc_num: str, salt: str) -> str:
    """Keyed hash (HMAC-SHA256) of a card number.

    A keyed hash, not a plain SHA-256: card numbers have little randomness, so a plain
    hash could be reversed by trying every possible number. Without the secret key that
    attack is impossible.
    """
    return hmac.new(salt.encode(), cc_num.encode(), hashlib.sha256).hexdigest()


def request_frame(txns: Sequence[IncomingTransaction]) -> pd.DataFrame:
    """New transactions as a DataFrame with the training column names."""
    return pd.DataFrame(
        {
            TIME_COL: pd.to_datetime([t.trans_time for t in txns]),
            CARD_COL: [t.card_hash for t in txns],
            "merchant": [t.merchant for t in txns],
            "category": [t.category for t in txns],
            "amt": [float(t.amount) for t in txns],
            "lat": [t.lat for t in txns],
            "long": [t.long for t in txns],
            "merch_lat": [t.merch_lat for t in txns],
            "merch_long": [t.merch_long for t in txns],
            "dob": pd.to_datetime([t.dob for t in txns]),
            "trans_num": [f"{NEW_PREFIX}{t.transaction_id}" for t in txns],
        }
    )


HISTORY_WINDOW = pd.Timedelta(hours=24)  # the longest rolling window in velocity.py


def history_since(txns: Sequence[IncomingTransaction]) -> datetime:
    """Earliest time whose transactions can fall in any new transaction's window."""
    return min(t.trans_time for t in txns) - HISTORY_WINDOW.to_pytimedelta()


def empty_prior() -> pd.DataFrame:
    return pd.DataFrame(columns=PRIOR_COLUMNS).rename_axis(CARD_COL)


def add_history_features(
    new: pd.DataFrame, recent: pd.DataFrame, prior: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Add HISTORY_FEATURES to `new` from the cards' stored history.

    `recent` (columns cc_num_hash, trans_time, amount, id) holds every stored
    transaction from ``history_since(...)`` on; `prior` summarises older ones per card
    (see ``fraud.db.repository.card_history``). Both may be empty: a new card, or the
    database is unavailable. Then every transaction gets the values a card's first
    transaction got in training.

    Transactions in one batch that share a card see each other in time order, exactly
    as if they had arrived one by one.
    """
    if recent.empty:
        combined = new.reset_index(drop=True)
    else:
        past = pd.DataFrame(
            {
                CARD_COL: recent["cc_num_hash"].to_numpy(),
                TIME_COL: pd.to_datetime(recent["trans_time"]).to_numpy(),
                "amt": recent["amount"].astype(float).to_numpy(),
                "trans_num": HISTORY_PREFIX + recent["id"].astype(str).to_numpy(),
            }
        )
        combined = pd.concat([past, new], ignore_index=True)
    prior = empty_prior() if prior is None else prior
    # The training function itself, so serving cannot drift from training (rule L9).
    with_features = add_velocity(combined, prior=prior)  # returned in input row order
    out = with_features.iloc[len(combined) - len(new) :].copy()
    out.index = new.index
    return out
