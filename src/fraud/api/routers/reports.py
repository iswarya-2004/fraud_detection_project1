"""Step 5.2-5.3: read endpoints that feed the dashboard.

The dashboard never connects to the database: it calls these endpoints with its own API
key. One service owns the data and its rules (e.g. card numbers are never returned).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.exc import SQLAlchemyError

from fraud.api.deps import SessionFactoryDep, require_api_key
from fraud.api.schemas import Decision, MonitoringSummary, PredictionList, PredictionRecord
from fraud.db.repository import list_predictions, monitoring_rows
from fraud.monitoring.summary import summarize

logger = logging.getLogger("fraud.api.reports")
router = APIRouter(tags=["reports"], dependencies=[Depends(require_api_key)])


def _db_unavailable(exc: Exception) -> HTTPException:
    logger.error("report_db_error", extra={"error_type": type(exc).__name__})
    return HTTPException(503, "Database unavailable, retry later")


@router.get("/predictions", response_model=PredictionList)
def predictions(
    factory: SessionFactoryDep,
    decision: Decision | None = None,
    unlabelled: bool = False,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> PredictionList:
    """Stored predictions, highest score first.

    The review queue is `?decision=review&unlabelled=true`.
    """
    try:
        with factory() as session:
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
    factory: SessionFactoryDep, days: Annotated[int, Query(ge=1, le=90)] = 7
) -> MonitoringSummary:
    """Volume, decisions, score distribution, latency and labels for the last `days`."""
    until = datetime.now(UTC)
    since = until - timedelta(days=days)
    try:
        with factory() as session:
            df = monitoring_rows(session, since)
    except SQLAlchemyError as exc:
        raise _db_unavailable(exc) from exc
    return MonitoringSummary(**summarize(df, since, until))
