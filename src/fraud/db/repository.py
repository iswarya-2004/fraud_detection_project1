"""Step 4.5: the queries the API runs. All SQL lives here, not in the route handlers."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraud.db.models import Feedback, MonitoringReport, Prediction, Transaction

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


# --- Phase 9: monitoring jobs ----------------------------------------------------------

DRIFT_COLUMNS = ["trans_time", "model_version", "score", "decision", "features"]


def drift_rows(session: Session, since: datetime, until: datetime) -> pd.DataFrame:
    """Predictions whose TRANSACTION time is in [since, until), with stored features.

    Windows use the transaction's own time (event time), not when it was scored, so
    replayed or late-arriving traffic lands in the week it belongs to. Rows scored before
    Phase 9 have no stored features and are skipped.
    """
    stmt = (
        select(
            Transaction.trans_time,
            Prediction.model_version,
            Prediction.score,
            Prediction.decision,
            Prediction.features,
        )
        .join(Transaction, Prediction.transaction_id == Transaction.id)
        .where(
            Transaction.trans_time >= since,
            Transaction.trans_time < until,
            Prediction.features.is_not(None),
        )
    )
    return pd.DataFrame(session.execute(stmt).all(), columns=DRIFT_COLUMNS)


def flag_counts(session: Session, since: datetime, until: datetime) -> tuple[int, int]:
    """(scored, flagged = review + block) for transactions in [since, until)."""
    flagged = func.count().filter(Prediction.decision.in_(["review", "block"]))
    stmt = (
        select(func.count(), flagged)
        .select_from(Prediction)
        .join(Transaction, Prediction.transaction_id == Transaction.id)
        .where(Transaction.trans_time >= since, Transaction.trans_time < until)
    )
    total, n_flagged = session.execute(stmt).one()
    return int(total), int(n_flagged)


PERFORMANCE_COLUMNS = ["trans_time", "score", "decision", "is_fraud", "source"]


def performance_rows(session: Session, since: datetime, until: datetime) -> pd.DataFrame:
    """Every prediction with transaction time in [since, until) and its label (if any)."""
    stmt = (
        select(
            Transaction.trans_time,
            Prediction.score,
            Prediction.decision,
            Feedback.is_fraud,
            Feedback.source,
        )
        .join(Transaction, Prediction.transaction_id == Transaction.id)
        .outerjoin(Feedback, Feedback.prediction_id == Prediction.id)
        .where(Transaction.trans_time >= since, Transaction.trans_time < until)
    )
    return pd.DataFrame(session.execute(stmt).all(), columns=PERFORMANCE_COLUMNS)


SHADOW_COLUMNS = [
    "trans_time",
    "model_version",
    "score",
    "decision",
    "shadow_model_version",
    "shadow_score",
    "shadow_decision",
    "is_fraud",
]


def shadow_rows(session: Session, since: datetime, until: datetime) -> pd.DataFrame:
    """Predictions WITH a shadow score in [since, until), and their label (if any)."""
    stmt = (
        select(
            Transaction.trans_time,
            Prediction.model_version,
            Prediction.score,
            Prediction.decision,
            Prediction.shadow_model_version,
            Prediction.shadow_score,
            Prediction.shadow_decision,
            Feedback.is_fraud,
        )
        .join(Transaction, Prediction.transaction_id == Transaction.id)
        .outerjoin(Feedback, Feedback.prediction_id == Prediction.id)
        .where(
            Transaction.trans_time >= since,
            Transaction.trans_time < until,
            Prediction.shadow_score.is_not(None),
        )
    )
    return pd.DataFrame(session.execute(stmt).all(), columns=SHADOW_COLUMNS)


def save_report(session: Session, report: MonitoringReport) -> MonitoringReport:
    session.add(report)
    session.commit()
    session.refresh(report)
    return report


def latest_report(session: Session, kind: str) -> MonitoringReport | None:
    stmt = (
        select(MonitoringReport)
        .where(MonitoringReport.kind == kind)
        .order_by(MonitoringReport.created_at.desc(), MonitoringReport.id.desc())
        .limit(1)
    )
    return session.execute(stmt).scalar_one_or_none()


def report_to_dict(report: MonitoringReport) -> dict:
    created = report.created_at
    if created.tzinfo is None:  # SQLite (unit tests) drops the time zone; stored as UTC
        created = created.replace(tzinfo=UTC)
    return {
        "kind": report.kind,
        "created_at": created,
        "window_start": report.window_start,
        "window_end": report.window_end,
        "model_version": report.model_version,
        "status": report.status,
        "summary": report.summary,
    }
