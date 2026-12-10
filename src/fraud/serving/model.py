"""Step 4.3: load the champion model once, then score, decide and explain.

Decision bands (see docs/api.md):

    score <  threshold              -> approve
    threshold <= score < block      -> review   (an analyst looks at it)
    score >= block                  -> block

`threshold` is the cost-optimal value chosen on the validation set in Phase 3 and stored
as a tag on the model version, so it always travels with its model. `block` is a
business policy setting (BLOCK_THRESHOLD).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer

from fraud.features.build import INPUT_COLUMNS, ROW_FEATURES
from fraud.serving.features import SUPPLIED_COLUMNS

logger = logging.getLogger(__name__)

TOP_K_REASONS = 5


class ModelContractError(RuntimeError):
    """The loaded model needs inputs the serving code cannot provide."""


def model_features(pipeline) -> list[str]:
    """The features the model really uses: the ColumnTransformer's allow-list.

    Phase 9 monitors exactly these for drift (a feature the model ignores cannot hurt it).
    """
    preprocessors = [s for _, s in pipeline.steps if isinstance(s, ColumnTransformer)]
    if len(preprocessors) != 1:
        raise ModelContractError("Expected exactly one ColumnTransformer in the pipeline")
    used: list[str] = []
    for name, _, columns in preprocessors[0].transformers_:
        if name != "remainder":
            used.extend(c for c in columns if c not in used)
    return used


def required_columns(pipeline) -> set[str]:
    """Input columns the pipeline really reads.

    = columns the FeatureBuilder needs + columns on the ColumnTransformer allow-list,
    minus the ones the FeatureBuilder creates itself.
    """
    return (set(model_features(pipeline)) - set(ROW_FEATURES)) | set(INPUT_COLUMNS)


@dataclass(frozen=True)
class ModelBundle:
    """Everything needed to serve one model version."""

    pipeline: Any
    name: str
    version: str
    threshold: float
    block_threshold: float
    explainer: shap.TreeExplainer = field(repr=False)
    input_columns: list[str] = field(repr=False)
    feature_columns: list[str] = field(repr=False, default_factory=list)  # model_features()

    def decide(self, score: float) -> str:
        if score >= self.block_threshold:
            return "block"
        if score >= self.threshold:
            return "review"
        return "approve"


def make_bundle(
    pipeline,
    name: str,
    version: str,
    threshold: float,
    block_threshold: float,
    supplied_columns: Iterable[str] = SUPPLIED_COLUMNS,
) -> ModelBundle:
    """Check the model against what serving can supply, then build the explainer.

    The saved pipeline insists on the exact columns it was fitted on (e.g. `gender`),
    even ones it never uses. Columns serving cannot supply are filled with missing
    values, which is safe only if the model truly ignores them. This check proves it at
    startup instead of failing (or silently mis-scoring) on the first request.
    """
    missing = required_columns(pipeline) - set(supplied_columns)
    if missing:
        raise ModelContractError(f"Model needs inputs serving cannot supply: {sorted(missing)}")
    if not 0 < threshold <= block_threshold <= 1:
        raise ModelContractError(
            f"Need 0 < threshold ({threshold}) <= block threshold ({block_threshold}) <= 1"
        )
    return ModelBundle(
        pipeline=pipeline,
        name=name,
        version=str(version),
        threshold=float(threshold),
        block_threshold=float(block_threshold),
        explainer=shap.TreeExplainer(pipeline.steps[-1][1]),
        input_columns=list(pipeline.steps[0][1].feature_names_in_),
        feature_columns=model_features(pipeline),
    )


def load_champion(settings) -> ModelBundle:
    """Load the model version behind the alias (e.g. fraud-detector@champion) from MLflow."""
    import mlflow  # imported here: slow to import, and only needed at startup
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient()
    mv = client.get_model_version_by_alias(settings.model_name, settings.model_alias)
    # Load by version number, not by alias: if the alias moves while we load, the
    # threshold and the model still belong to the same version.
    pipeline = mlflow.sklearn.load_model(f"models:/{settings.model_name}/{mv.version}")
    if "threshold" not in mv.tags:
        raise ModelContractError(f"Model version {mv.version} has no 'threshold' tag")
    bundle = make_bundle(
        pipeline,
        name=settings.model_name,
        version=mv.version,
        threshold=float(mv.tags["threshold"]),
        block_threshold=settings.block_threshold,
    )
    logger.info(
        "model_loaded",
        extra={
            "model_name": bundle.name,
            "model_version": bundle.version,
            "threshold": bundle.threshold,
            "block_threshold": bundle.block_threshold,
        },
    )
    return bundle


def _readable(value: Any) -> Any:
    """JSON-friendly feature value (NaN -> None, numpy -> Python)."""
    if value is None or (isinstance(value, float | np.floating) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    return round(value, 4) if isinstance(value, float) else value


class Scored(NamedTuple):
    scores: np.ndarray  # risk score per row, in [0, 1]
    reasons: list[list[dict]]  # top-k {feature, value, contribution} per row
    log_odds: np.ndarray  # the model's raw output per row (before the sigmoid)
    base_value: float  # the model's average raw output: where every explanation starts
    features: list[dict]  # the model's feature values per row (stored for drift checks)


def score_and_explain(bundle: ModelBundle, frame: pd.DataFrame, k: int = TOP_K_REASONS) -> Scored:
    """Fraud scores and the top-k SHAP reasons for each row of `frame`.

    SHAP is additive: base_value + (sum of ALL feature contributions) = log_odds. That
    is what lets a waterfall chart walk from the average to this transaction's score.

    The preprocessing runs ONCE; its output feeds both the model and the explainer
    (running the full pipeline and then preprocessing again for SHAP would double the
    cost, measured at ~13 ms per call).
    """
    X = frame.reindex(columns=bundle.input_columns)  # unused training columns -> NaN
    readable = None
    for _, step in bundle.pipeline.steps[:-1]:
        if hasattr(step, "fit_resample"):  # samplers only act during training
            continue
        X = step.transform(X)
        if readable is None:
            readable = X  # after the FeatureBuilder: values an analyst understands
    model = bundle.pipeline.steps[-1][1]
    scores = model.predict_proba(X)[:, 1]

    contributions = bundle.explainer.shap_values(X)
    if isinstance(contributions, list):  # some models return one array per class
        contributions = contributions[1]
    contributions = np.asarray(contributions)
    if contributions.ndim == 3:
        contributions = contributions[:, :, 1]
    base_value = float(np.ravel(bundle.explainer.expected_value)[-1])  # fraud class
    log_odds = base_value + contributions.sum(axis=1)

    names = list(X.columns)
    values = readable.reindex(columns=names).astype(object).to_numpy()
    reasons = []
    for i in range(len(X)):
        top = np.argsort(-np.abs(contributions[i]))[:k]
        reasons.append(
            [
                {
                    "feature": names[j],
                    "value": _readable(values[i, j]),
                    "contribution": round(float(contributions[i, j]), 4),
                }
                for j in top
            ]
        )
    features = [
        {name: _readable(v) for name, v in zip(bundle.feature_columns, row, strict=True)}
        for row in readable.reindex(columns=bundle.feature_columns).astype(object).to_numpy()
    ]
    return Scored(scores, reasons, log_odds, base_value, features)
