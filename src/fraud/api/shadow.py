"""Phase 10 shadow mode: score live traffic with the challenger, act only on the champion.

Runs as a background task AFTER the response is sent and BEFORE the rows are stored
(FastAPI runs a request's background tasks in the order they were added), so the
caller's latency is unchanged and the shadow result lands in the same database row as
the champion's. Same feature frame as the champion: the comparison is like for like.

No SHAP here: explanations are for analysts acting on a decision, and nobody acts on a
shadow decision. That keeps the extra CPU per transaction small.

A shadow failure must never cost a prediction: errors are logged and counted, and the
rows are stored without shadow values.
"""

from __future__ import annotations

import logging

import pandas as pd

from fraud.api import metrics
from fraud.db import models
from fraud.serving.model import ModelBundle

logger = logging.getLogger("fraud.api.shadow")


def score_shadow(
    shadow: ModelBundle,
    frame: pd.DataFrame,
    records: list[tuple[models.Transaction, models.Prediction]],
) -> None:
    try:
        X = frame.reindex(columns=shadow.input_columns)
        scores = shadow.pipeline.predict_proba(X)[:, 1]
    except Exception as exc:
        logger.warning("shadow_failed", extra={"error_type": type(exc).__name__})
        metrics.SHADOW_FAILURES.inc(len(records))
        return
    for (_, pred), score in zip(records, scores, strict=True):
        decision = shadow.decide(float(score))
        pred.shadow_model_version = shadow.version
        pred.shadow_score = float(score)
        pred.shadow_decision = decision
        metrics.SHADOW_PREDICTIONS.labels(decision, shadow.version).inc()
