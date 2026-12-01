"""Step 2.4: the feature pipeline, FeatureBuilder + ColumnTransformer.

    pipe = build_feature_pipeline("linear")
    pipe.fit(X_train)          # learns imputation medians, scaling, categories: train only
    pipe.transform(X_valid)    # applies the *same* learned transformation

In Phase 3 a model is appended as the last step, so ``pipeline.predict`` in the API runs
exactly the transformation that was fitted during training.

The ColumnTransformer is an **allow-list**: only the columns named below reach the model.
IDs (cc_num, trans_num), the label, gender, names and raw coordinates are dropped by
construction (``remainder="drop"``).
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from fraud.features.build import FeatureBuilder

ModelType = Literal["linear", "tree"]

CATEGORICAL_FEATURES = ["category"]

# Linear models: log-transform heavy right tails, then scale.
LINEAR_LOG_FEATURES = ["amt_sum_24h", "amt_to_card_mean_ratio", "hours_since_prev_txn"]
LINEAR_PLAIN_FEATURES = [
    "amt_log",
    "hour",
    "day_of_week",
    "is_night",
    "age",
    "distance_km",
    "txn_count_1h",
    "txn_count_24h",
]

# Tree models: split thresholds are unaffected by monotonic transforms or scaling, so raw
# values pass through. The only missing value (hours_since_prev_txn on a card's first
# transaction) becomes -1, a value trees can isolate with one split. A constant learns
# nothing from data, and it keeps resamplers such as SMOTE (which reject NaN) usable.
TREE_MISSING_VALUE = -1
TREE_NUMERIC_FEATURES = [
    "amt",
    "hour",
    "day_of_week",
    "is_night",
    "age",
    "distance_km",
    "txn_count_1h",
    "txn_count_24h",
    "amt_sum_24h",
    "amt_to_card_mean_ratio",
    "hours_since_prev_txn",
]

ALL_FEATURES = set(
    LINEAR_LOG_FEATURES + LINEAR_PLAIN_FEATURES + TREE_NUMERIC_FEATURES + CATEGORICAL_FEATURES
)


def build_preprocessor(
    model_type: ModelType = "linear", drop: Collection[str] = ()
) -> ColumnTransformer:
    """Column-wise preprocessing. All parameters are learned in ``fit`` (train only).

    `drop` removes features by name (used by feature selection, step 2.5).
    """
    unknown = set(drop) - set(ALL_FEATURES)
    if unknown:
        raise ValueError(f"Cannot drop unknown features: {sorted(unknown)}")

    def keep(cols: list[str]) -> list[str]:
        return [c for c in cols if c not in drop]

    if model_type == "linear":
        # add_indicator=True adds a "was missing" flag (a card's first transaction).
        log_branch = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
            StandardScaler(),
        )
        plain_branch = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        transformers = [
            ("log_num", log_branch, keep(LINEAR_LOG_FEATURES)),
            ("num", plain_branch, keep(LINEAR_PLAIN_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                keep(CATEGORICAL_FEATURES),
            ),
        ]
    elif model_type == "tree":
        transformers = [
            (
                "num",
                SimpleImputer(strategy="constant", fill_value=TREE_MISSING_VALUE),
                keep(TREE_NUMERIC_FEATURES),
            ),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                keep(CATEGORICAL_FEATURES),
            ),
        ]
    else:
        raise ValueError(f"model_type must be 'linear' or 'tree', got {model_type!r}")

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_feature_pipeline(
    model_type: ModelType = "linear", drop: Collection[str] = ()
) -> Pipeline:
    """FeatureBuilder (stateless) followed by the fitted ColumnTransformer."""
    pipe = Pipeline(
        [("features", FeatureBuilder()), ("preprocess", build_preprocessor(model_type, drop))]
    )
    return pipe.set_output(transform="pandas")
