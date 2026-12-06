"""Step 4.5: the queries the API runs. All SQL lives here, not in the route handlers."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraud.db.models import Feedback, Prediction, Transaction

HISTORY_COLUMNS = ["cc_num_hash", "trans_time", "amount", "id"]
PRIOR_COLUMNS = ["cc_num_hash", "prior_count", "prior_sum", "prior_last_time"]


class PredictionNotFoundError(LookupError):
    pass


class AlreadyLabelledError(ValueError):
    pass


def card_history(
    session: Session, card_hashes: Iterable[str], since: datetime, until: datetime
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The velocity query, in two parts (both served by the (cc_num_hash, trans_time) index).

    1. `recent`: every transaction of these cards with since <= trans_time <= until.
       The API passes since = earliest new transaction - 24 h, which covers every
       rolling window.
    2. `prior`: ONE summary row per card for everything older than `since`: count, sum
       of amounts and latest time. That is all the "mean of previous amounts" and
       "hours since previous transaction" features need from the older past.

    Loading a card's full history instead (median ~2,200 rows here) cost ~100 ms per
    request in transfer and DataFrame building, breaking the 100 ms latency target.
    """
    hashes = sorted(set(card_hashes))
    recent_stmt = (
        select(Transaction.cc_num_hash, Transaction.trans_time, Transaction.amount, Transaction.id)
        .where(
            Transaction.cc_num_hash.in_(hashes),
            Transaction.trans_time >= since,
            Transaction.trans_time <= until,
        )
        .order_by(Transaction.cc_num_hash, Transaction.trans_time)
    )
    prior_stmt = (
        select(
            Transaction.cc_num_hash,
            func.count(),
            func.sum(Transaction.amount),
            func.max(Transaction.trans_time),
        )
        .where(Transaction.cc_num_hash.in_(hashes), Transaction.trans_time < since)
        .group_by(Transaction.cc_num_hash)
    )
    recent = pd.DataFrame(session.execute(recent_stmt).all(), columns=HISTORY_COLUMNS)
    prior = pd.DataFrame(session.execute(prior_stmt).all(), columns=PRIOR_COLUMNS)
    prior["prior_sum"] = prior["prior_sum"].astype(float)  # NUMERIC sum -> Decimal
    return recent, prior.set_index("cc_num_hash")


def save_scored(session: Session, records: Sequence[tuple[Transaction, Prediction]]) -> None:
    """Insert transactions and their predictions in one database transaction.

    Transactions are flushed first: each prediction's foreign key points at its
    transaction, and the database rejects a prediction whose transaction isn't there.
    """
    session.add_all([txn for txn, _ in records])
    session.flush()
    session.add_all([pred for _, pred in records])
    session.commit()


def add_feedback(
    session: Session, prediction_id: uuid.UUID, is_fraud: bool, source: str
) -> Feedback:
    """Attach a label to a prediction. One label per prediction (audit trail)."""
    if session.get(Prediction, prediction_id) is None:
        raise PredictionNotFoundError(str(prediction_id))
    feedback = Feedback(prediction_id=prediction_id, is_fraud=is_fraud, source=source)
    session.add(feedback)
    try:
        session.commit()
    except IntegrityError as exc:  # UNIQUE(prediction_id): already labelled
        session.rollback()
        raise AlreadyLabelledError(str(prediction_id)) from exc
    session.refresh(feedback)
    return feedback


def list_predictions(
    session: Session, decision: str | None, unlabelled: bool, limit: int
) -> list[tuple[Prediction, Transaction, Feedback | None]]:
    """Predictions with their transaction and label (if any), highest risk first.

    The review queue = decision "review" and no label yet: the work still to do.
    """
    stmt = (
        select(Prediction, Transaction, Feedback)
        .join(Transaction, Prediction.transaction_id == Transaction.id)
        .outerjoin(Feedback, Feedback.prediction_id == Prediction.id)
    )
    if decision is not None:
        stmt = stmt.where(Prediction.decision == decision)
    if unlabelled:
        stmt = stmt.where(Feedback.id.is_(None))
    stmt = stmt.order_by(Prediction.score.desc(), Prediction.created_at).limit(limit)
    return [tuple(row) for row in session.execute(stmt).all()]


MONITORING_COLUMNS = [
    "created_at",
    "decision",
    "score",
    "latency_ms",
    "history_available",
    "is_fraud",
]


def monitoring_rows(session: Session, since: datetime) -> pd.DataFrame:
    """One small row per prediction since `since` (plus its label, if one arrived).

    Aggregated in Python by fraud.monitoring.summary; fine at this project's scale. At
    real volume the aggregation would move into SQL or a metrics system (Phase 7).
    """
    stmt = (
        select(
            Prediction.created_at,
            Prediction.decision,
            Prediction.score,
            Prediction.latency_ms,
            Prediction.history_available,
            Feedback.is_fraud,
        )
        .outerjoin(Feedback, Feedback.prediction_id == Prediction.id)
        .where(Prediction.created_at >= since)
    )
    return pd.DataFrame(session.execute(stmt).all(), columns=MONITORING_COLUMNS)
