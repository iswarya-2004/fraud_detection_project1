"""Step 4.5: delayed ground-truth labels (FR-5).

An analyst (or a chargeback import) reports what really happened. Labels join to
predictions by ID; that join is what makes monitoring real performance and retraining
possible (Phase 7).
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from fraud.api.deps import SessionFactoryDep, require_api_key
from fraud.api.schemas import FeedbackRequest, FeedbackResponse
from fraud.db.repository import AlreadyLabelledError, PredictionNotFoundError, add_feedback

logger = logging.getLogger("fraud.api.feedback")
router = APIRouter(tags=["feedback"], dependencies=[Depends(require_api_key)])


@router.post("/feedback/{prediction_id}", response_model=FeedbackResponse, status_code=201)
def feedback(
    prediction_id: uuid.UUID,
    body: FeedbackRequest,
    factory: SessionFactoryDep,
) -> FeedbackResponse:
    """Record whether a scored transaction was really fraud. One label per prediction."""
    try:
        with factory() as session:
            row = add_feedback(session, prediction_id, body.is_fraud, body.source)
    except PredictionNotFoundError as exc:
        raise HTTPException(404, f"Prediction {prediction_id} not found") from exc
    except AlreadyLabelledError as exc:
        raise HTTPException(409, f"Prediction {prediction_id} already has a label") from exc
    except SQLAlchemyError as exc:
        logger.error("feedback_db_error", extra={"error_type": type(exc).__name__})
        raise HTTPException(503, "Database unavailable, retry later") from exc
    logger.info(
        "feedback_recorded",
        extra={
            "prediction_id": str(prediction_id),
            "is_fraud": body.is_fraud,
            "source": body.source,
        },
    )
    return FeedbackResponse(
        prediction_id=row.prediction_id,
        is_fraud=row.is_fraud,
        source=row.source,
        labelled_at=row.labelled_at,
    )
