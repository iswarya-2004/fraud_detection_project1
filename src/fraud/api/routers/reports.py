"""Step 5.2-5.3: read endpoints that feed the dashboard.

The dashboard never connects to the database: it calls these endpoints with its own API
key. One service owns the data and its rules (e.g. card numbers are never returned).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from fraud.api.deps import SessionFactoryDep, SettingsDep, require_api_key
from fraud.api.schemas import (
    Decision,
    MonitoringReportOut,
    MonitoringSummary,
    PredictionList,
    PredictionRecord,
)
from fraud.db.repository import latest_report, list_predictions, monitoring_rows, report_to_dict
from fraud.monitoring.summary import summarize

logger = logging.getLogger("fraud.api.reports")
router = APIRouter(tags=["reports"], dependencies=[Depends(require_api_key)])


@contextmanager
def report_session(factory: sessionmaker[Session], timeout_ms: int) -> Iterator[Session]:
    """A session whose queries may run up to `timeout_ms` instead of the scoring limit.

    The engine sets the short scoring timeout on every connection. `SET LOCAL` raises it
    for this transaction only, so the pooled connection goes back with the short limit.
    """
    with factory() as session:
        if session.get_bind().dialect.name == "postgresql":
            session.execute(text(f"SET LOCAL statement_timeout = {int(timeout_ms)}"))
        yield session


def _db_unavailable(exc: Exception) -> HTTPException:
    logger.error("report_db_error", extra={"error_type": type(exc).__name__})
    return HTTPException(503, "Database unavailable, retry later")


@router.get("/predictions", response_model=PredictionList)
def predictions(
    factory: SessionFactoryDep,
    settings: SettingsDep,
    decision: Decision | None = None,
    unlabelled: bool = False,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> PredictionList:
    """Stored predictions, highest score first.

    The review queue is `?decision=review&unlabelled=true`.
    """
    try:
        with report_session(factory, settings.db_report_timeout_ms) as session:
            rows = list_predictions(session, decision, unlabelled, limit)
    except SQLAlchemyError as exc:
        raise _db_unavailable(exc) from exc
    records = [
        PredictionRecord(
            prediction_id=p.id,
            created_at=p.created_at,
            score=p.score,
            decision=p.decision,
            model_version=p.model_version,
            top_features=p.top_features or [],
            trans_time=t.trans_time,
            amount=t.amount,
            merchant=t.merchant,
            category=t.category,
            label=None if f is None else f.is_fraud,
        )
        for p, t, f in rows
    ]
    return PredictionList(count=len(records), predictions=records)


@router.get("/monitoring/summary", response_model=MonitoringSummary)
def monitoring_summary(
    factory: SessionFactoryDep, settings: SettingsDep, days: Annotated[int, Query(ge=1, le=90)] = 7
) -> MonitoringSummary:
    """Volume, decisions, score distribution, latency and labels for the last `days`."""
    until = datetime.now(UTC)
    since = until - timedelta(days=days)
    try:
        with report_session(factory, settings.db_report_timeout_ms) as session:
            df = monitoring_rows(session, since)
            drift = latest_report(session, "drift")
    except SQLAlchemyError as exc:
        raise _db_unavailable(exc) from exc
    summary = summarize(df, since, until)
    if drift is not None:
        summary["drift"] = {
            "created_at": drift.created_at,
            "status": drift.status,
            "share_drifted": drift.summary.get("share_drifted"),
            "drifted_features": drift.summary.get("drifted_features", []),
        }
    return MonitoringSummary(**summary)


@router.get("/monitoring/reports/latest", response_model=MonitoringReportOut)
def latest_monitoring_report(
    factory: SessionFactoryDep,
    settings: SettingsDep,
    kind: Literal["drift", "performance", "shadow"],
) -> MonitoringReportOut:
    """The latest drift, performance or shadow report written by the batch jobs."""
    try:
        with report_session(factory, settings.db_report_timeout_ms) as session:
            report = latest_report(session, kind)
    except SQLAlchemyError as exc:
        raise _db_unavailable(exc) from exc
    if report is None:
        raise HTTPException(404, f"No {kind} report yet: run python -m fraud.monitoring.jobs")
    return MonitoringReportOut(**report_to_dict(report))
