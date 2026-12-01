"""Model factories and the full training pipeline.

    pipe = build_model_pipeline("lgbm")
    pipe.fit(X_train, y_train)

Pipeline steps:  features -> preprocess -> [sampler] -> model

It is an imblearn Pipeline, so an optional resampler (SMOTE, undersampling) runs **only
during fit**, on the rows passed to fit. In cross-validation those are the training
folds only; validation folds and real predictions are never resampled.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any, Literal

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from fraud.features.build import FeatureBuilder
from fraud.features.pipeline import ModelType, build_preprocessor

RANDOM_STATE = 42

ModelName = Literal["dummy", "logreg", "rf", "xgb", "lgbm"]
Imbalance = Literal["none", "weights", "smote", "undersample"]

# Resamplers target a 1:10 fraud:legit ratio (not 1:1): enough to rebalance without
# discarding ~99% of legit rows (undersampling) or inventing ~1M fake frauds (SMOTE).
RESAMPLE_RATIO = 0.1

# Which preprocessing each model gets (see fraud.features.pipeline).
PREPROCESSING: dict[str, ModelType] = {
    "dummy": "tree",
    "logreg": "linear",
    "rf": "tree",
    "xgb": "tree",
    "lgbm": "tree",
}


def make_model(
    name: ModelName,
    imbalance: Imbalance = "weights",
    params: dict[str, Any] | None = None,
    pos_weight: float | None = None,
) -> Any:
    """Return an unfitted classifier.

    imbalance="weights" uses each library's class weighting. XGBoost needs an explicit
    ``pos_weight`` (= n_legit / n_fraud of the training data); the others compute it
    from the labels they are fitted on.
    """
    weighted = imbalance == "weights"
    p = dict(params or {})
    if name == "dummy":
        # Always predicts the training fraud rate: PR-AUC equals the fraud rate.
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return LogisticRegression(max_iter=2000, class_weight="balanced" if weighted else None, **p)
    if name == "rf":
        defaults = dict(
            n_estimators=300,
            min_samples_leaf=20,
            max_samples=0.3,  # each tree sees 30% of rows: much faster on 1.3M rows
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        return RandomForestClassifier(
            class_weight="balanced_subsample" if weighted else None, **{**defaults, **p}
        )
    if name == "xgb":
        if weighted and pos_weight is None:
            raise ValueError("XGBoost with weights needs pos_weight = n_legit / n_fraud")
        defaults = dict(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        return XGBClassifier(scale_pos_weight=pos_weight if weighted else 1.0, **{**defaults, **p})
    if name == "lgbm":
        defaults = dict(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=63,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
        return LGBMClassifier(class_weight="balanced" if weighted else None, **{**defaults, **p})
    raise ValueError(f"Unknown model {name!r}")


def make_sampler(imbalance: Imbalance) -> Any | None:
    if imbalance == "smote":
        return SMOTE(sampling_strategy=RESAMPLE_RATIO, random_state=RANDOM_STATE)
    if imbalance == "undersample":
        return RandomUnderSampler(sampling_strategy=RESAMPLE_RATIO, random_state=RANDOM_STATE)
    return None


def build_model_pipeline(
    name: ModelName,
    imbalance: Imbalance = "weights",
    params: dict[str, Any] | None = None,
    pos_weight: float | None = None,
    drop: Collection[str] = (),
) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("features", FeatureBuilder()),
        ("preprocess", build_preprocessor(PREPROCESSING[name], drop)),
    ]
    sampler = make_sampler(imbalance)
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", make_model(name, imbalance, params, pos_weight)))
    return Pipeline(steps).set_output(transform="pandas")


def pos_weight_for(y) -> float:
    """n_legit / n_fraud: the standard scale_pos_weight for XGBoost."""
    n_pos = int(y.sum())
    return (len(y) - n_pos) / n_pos
