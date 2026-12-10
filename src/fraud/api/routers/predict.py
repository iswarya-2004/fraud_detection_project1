"""Step 4.3: scoring endpoints.

Request flow for POST /v1/predict:
  1. API key checked, then Pydantic validates the body (422 on bad input).
  2. Card number -> keyed hash. The raw number goes no further.
  3. Velocity query: the card's stored history (short DB timeout; if it fails, the
     transaction is scored as a new card and `history_available` is false).
  4. Same feature code as training -> model -> score -> decision -> top-5 SHAP reasons.
  5. Response sent. THEN background tasks: the shadow model (Phase 10, if configured)
     scores the same features, and the transaction and prediction are stored.

Endpoints are plain `def` (not `async def`): scoring is CPU work and the database
driver is synchronous, so FastAPI runs them in a thread pool, keeping the event loop
free for other requests.
"""

from __future__ import annotations

import logging
import time
import uuid

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends
from psycopg.errors import QueryCanceled
from sqlalchemy.orm import Session, sessionmaker

from fraud.api import metrics
from fraud.api.breaker import CircuitBreaker
from fraud.api.deps import (
    BreakerDep,
    BundleDep,
    SessionFactoryDep,
    SettingsDep,
    ShadowDep,
    require_api_key,
)
from fraud.api.observability import request_id_var
from fraud.api.persistence import persist_scored
from fraud.api.schemas import BatchRequest, BatchResponse, ModelInfo, Prediction, Transaction
from fraud.api.shadow import score_shadow
from fraud.db import models
from fraud.db.repository import HISTORY_COLUMNS, card_history
from fraud.serving.features import (
    IncomingTransaction,
    add_history_features,
    empty_prior,
    hash_card,
    history_since,
    request_frame,
)
from fraud.serving.model import ModelBundle, score_and_explain
from fraud.settings import Settings

logger = logging.getLogger("fraud.api.predict")
router = APIRouter(tags=["predict"], dependencies=[Depends(require_api_key)])


def _history(
    factory: sessionmaker[Session],
    txns: list[IncomingTransaction],
    breaker: CircuitBreaker | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    if breaker is not None and not breaker.allow():  # database failed moments ago
        return pd.DataFrame(columns=HISTORY_COLUMNS), empty_prior(), False
    try:
        with factory() as session:
            recent, prior = card_history(
                session,
                [t.card_hash for t in txns],
                since=history_since(txns),
                until=max(t.trans_time for t in txns),
            )
        if breaker is not None:
            breaker.success()
        return recent, prior, True
    except Exception as exc:
        logger.warning("history_unavailable", extra={"error_type": type(exc).__name__})
        if breaker is not None and _is_connection_error(exc):
            breaker.failure()
        return pd.DataFrame(columns=HISTORY_COLUMNS), empty_prior(), False


def _is_connection_error(exc: Exception) -> bool:
    """Database unreachable, as opposed to one slow query.

    A statement timeout (PostgreSQL "QueryCanceled") on one busy card must not switch
    history off for everybody: only other errors open the breaker.
    """
    return not isinstance(getattr(exc, "orig", None), QueryCanceled)


def _score(
    txns_in: list[Transaction],
    bundle: ModelBundle,
    settings: Settings,
    factory: sessionmaker[Session],
    background: BackgroundTasks,
    shadow: ModelBundle | None = None,
    breaker: CircuitBreaker | None = None,
) -> list[Prediction]:
    start = time.perf_counter()
    salt = settings.card_hash_salt.get_secret_value()
    txns = [
        IncomingTransaction(
            transaction_id=uuid.uuid4(),
            card_hash=hash_card(t.cc_num, salt),
            **t.model_dump(exclude={"cc_num"}),
        )
        for t in txns_in
    ]

    t_query = time.perf_counter()
    recent, prior, history_ok = _history(factory, txns, breaker)
    t_features = time.perf_counter()
    frame = add_history_features(request_frame(txns), recent, prior)
    t_model = time.perf_counter()
    scored = score_and_explain(bundle, frame)
    end = time.perf_counter()
    latency_ms = round((end - start) * 1000, 2)
    # Per-stage timings in the log: when latency rises, this shows which stage to fix.
    stages_ms = {
        "prepare": round((t_query - start) * 1000, 2),
        "history_query": round((t_features - t_query) * 1000, 2),
        "features": round((t_model - t_features) * 1000, 2),
        "model_and_shap": round((end - t_model) * 1000, 2),
    }
    request_id = request_id_var.get() or ""
    for stage, ms in stages_ms.items():
        metrics.STAGE_DURATION.labels(stage).observe(ms / 1000)
    if not history_ok:
        metrics.HISTORY_UNAVAILABLE.inc(len(txns))

    predictions, records = [], []
    rows = zip(
        txns_in, txns, scored.scores, scored.reasons, scored.log_odds, scored.features, strict=True
    )
    for t_in, txn, score, top, log_odds, features in rows:
        score = float(score)
        pred = Prediction(
            prediction_id=uuid.uuid4(),
            request_id=request_id,
            score=round(score, 6),
            decision=bundle.decide(score),
            threshold=bundle.threshold,
            block_threshold=bundle.block_threshold,
            model_name=bundle.name,
            model_version=bundle.version,
            top_features=top,
            base_value=round(scored.base_value, 6),
            log_odds=round(float(log_odds), 6),
            history_available=history_ok,
            latency_ms=latency_ms,
        )
        predictions.append(pred)
        metrics.PREDICTIONS.labels(pred.decision, bundle.version).inc()
        metrics.SCORE.observe(score)
        records.append(
            (
                models.Transaction(
                    id=txn.transaction_id,
                    cc_num_hash=txn.card_hash,
                    trans_time=txn.trans_time,
                    amount=txn.amount,
                    merchant=txn.merchant,
                    category=txn.category,
                    payload=t_in.model_dump(mode="json", exclude={"cc_num"}),
                ),
                models.Prediction(
                    id=pred.prediction_id,
                    transaction_id=txn.transaction_id,
                    model_name=pred.model_name,
                    model_version=pred.model_version,
                    score=score,
                    threshold=pred.threshold,
                    decision=pred.decision,
                    top_features=top,
                    history_available=history_ok,
                    latency_ms=latency_ms,
                    request_id=request_id,
                    features=features,
                ),
            )
        )

    if shadow is not None:  # added first: runs before the rows are stored
        background.add_task(score_shadow, shadow, frame, records)
    background.add_task(persist_scored, factory, records, settings.fallback_log_path, breaker)
    logger.info(
        "scored",
        extra={
            "count": len(predictions),
            "model_version": bundle.version,
            "decisions": [p.decision for p in predictions][:20],
            "history_available": history_ok,
            "latency_ms": latency_ms,
            "stages_ms": stages_ms,
        },
    )
    return predictions


@router.post("/predict", response_model=Prediction)
def predict(
    txn: Transaction,
    background: BackgroundTasks,
    bundle: BundleDep,
    settings: SettingsDep,
    factory: SessionFactoryDep,
    shadow: ShadowDep,
    breaker: BreakerDep,
) -> Prediction:
    """Score one transaction: risk score, decision and the top-5 reasons."""
    return _score([txn], bundle, settings, factory, background, shadow, breaker)[0]


@router.post("/predict/batch", response_model=BatchResponse)
def predict_batch(
    body: BatchRequest,
    background: BackgroundTasks,
    bundle: BundleDep,
    settings: SettingsDep,
    factory: SessionFactoryDep,
    shadow: ShadowDep,
    breaker: BreakerDep,
) -> BatchResponse:
    """Score up to 1,000 transactions in one call (latency_ms is for the whole batch)."""
    predictions = _score(body.transactions, bundle, settings, factory, background, shadow, breaker)
    return BatchResponse(count=len(predictions), predictions=predictions)


@router.get("/model", response_model=ModelInfo)
def model_info(bundle: BundleDep) -> ModelInfo:
    """Which model version is serving, and its decision thresholds."""
    return ModelInfo(
        model_name=bundle.name,
        model_version=bundle.version,
        threshold=bundle.threshold,
        block_threshold=bundle.block_threshold,
    )
