"""Step 4.4: database tables (SQLAlchemy ORM).

Schema changes are made ONLY through Alembic migrations (migrations/versions/), never by
editing the live database by hand. After changing this file:

    alembic revision --autogenerate -m "describe the change"
    alembic upgrade head

Design decisions:
- Card numbers are stored only as a keyed hash (HMAC-SHA256): enough to group a card's
  history, impossible to read back (PCI-DSS mindset).
- `trans_time` has no time zone, like the training data: it is the cardholder's local
  time, and the model's `hour` / `is_night` features depend on exactly that.
- Labels live in their own `feedback` table: they arrive weeks later from another
  source, and updating `predictions` in place would lose the audit trail.
- JSON columns become JSONB on PostgreSQL; plain JSON elsewhere (SQLite in unit tests).
- Phase 9 only ADDS (a nullable column, a new table): old code keeps working against the
  new schema, so a rollback to the previous image is safe (expand/contract, Phase 8).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

JSONType = JSON().with_variant(JSONB(), "postgresql")

DECISIONS = ("approve", "review", "block")
FEEDBACK_SOURCES = ("analyst", "chargeback")
REPORT_KINDS = ("drift", "performance", "shadow")


class Base(DeclarativeBase):
    pass


class Transaction(Base):
    """A transaction as received. Also the card history behind the velocity features."""

    __tablename__ = "transactions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    cc_num_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    trans_time: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    # asdecimal=False returns floats, the type the feature code expects.
    amount: Mapped[float] = mapped_column(Numeric(12, 2, asdecimal=False), nullable=False)
    merchant: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(Text, nullable=False)
    # The validated request without the card number (lat/long, dob, ...).
    payload: Mapped[dict | None] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        # The velocity query filters by card and time: without this index it scans the
        # whole table and p95 latency grows with every transaction stored. INCLUDE
        # (amount) makes it a covering index: the query is answered from the index
        # alone, without visiting the table rows scattered across ~4,000 pages.
        Index(
            "ix_transactions_card_time_amount",
            "cc_num_hash",
            "trans_time",
            postgresql_include=["amount"],
        ),
    )


class Prediction(Base):
    """One row per scored transaction."""

    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    transaction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("transactions.id"), nullable=False
    )
    model_name: Mapped[str] = mapped_column(Text, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(Text, nullable=False)
    top_features: Mapped[list | None] = mapped_column(JSONType)
    history_available: Mapped[bool] = mapped_column(Boolean, nullable=False)
    latency_ms: Mapped[float | None] = mapped_column(Float)
    request_id: Mapped[str | None] = mapped_column(Text)
    # Phase 9: the model's feature values as served ({"amt": 812.5, "category": ...}),
    # compared with the training-time reference by the drift job. NULL for older rows.
    features: Mapped[dict | None] = mapped_column(JSONType)
    # Phase 10 shadow mode: what the CHALLENGER would have said about the same features.
    # Never shown to the caller, never acted on; NULL when no shadow model is configured.
    shadow_model_version: Mapped[str | None] = mapped_column(Text)
    shadow_score: Mapped[float | None] = mapped_column(Float)
    shadow_decision: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
    )

    __table_args__ = (
        CheckConstraint("score >= 0 AND score <= 1", name="ck_predictions_score_range"),
        CheckConstraint(
            "decision IN ('approve', 'review', 'block')", name="ck_predictions_decision"
        ),
    )


class Feedback(Base):
    """A ground-truth label for a past prediction (from an analyst or a chargeback)."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("predictions.id"), nullable=False, unique=True
    )
    is_fraud: Mapped[bool] = mapped_column(Boolean, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    labelled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint("source IN ('analyst', 'chargeback')", name="ck_feedback_source"),
    )


class MonitoringReport(Base):
    """Phase 9: the result of one drift, performance (or, Phase 10, shadow) job run.

    The jobs run in batch (e.g. weekly); the API reads the latest report of each kind for
    the dashboard and turns its key numbers into Prometheus metrics for alerting.
    """

    __tablename__ = "monitoring_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=False), nullable=False)
    model_version: Mapped[str | None] = mapped_column(Text)
    # ok | alert | insufficient_data
    status: Mapped[str] = mapped_column(Text, nullable=False)
    summary: Mapped[dict] = mapped_column(JSONType, nullable=False)

    __table_args__ = (
        CheckConstraint(
            "kind IN ('drift', 'performance', 'shadow')", name="ck_monitoring_reports_kind"
        ),
        Index("ix_monitoring_reports_kind_created", "kind", "created_at"),
    )
