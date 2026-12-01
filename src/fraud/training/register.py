"""Step 3.9: serialise the pipeline to MLflow, register it, and point the champion alias.

The whole pipeline (FeatureBuilder -> preprocessing -> model) is saved as ONE artifact,
so the API loads `models:/fraud-detector@champion` and runs exactly what was trained.
Promoting a new model is just moving the alias; no code change is needed.

The decision threshold is stored on the model version as a tag, so the threshold always
travels with the model it was chosen for.
"""

from __future__ import annotations

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

MODEL_NAME = "fraud-detector"
CHAMPION_ALIAS = "champion"

# MLflow saves scikit-learn models with skops, which refuses to load any class that is
# not explicitly trusted (loading an arbitrary pickle can execute code). This allow-list
# names the extra classes our pipelines contain; anything new fails loudly on purpose.
TRUSTED_TYPES = [
    "collections.OrderedDict",
    "numpy.dtype",
    "fraud.features.build.FeatureBuilder",
    "imblearn.pipeline.Pipeline",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def log_and_register(
    pipeline,
    X_example: pd.DataFrame,
    threshold: float,
    tags: dict[str, str] | None = None,
    alias: str | None = CHAMPION_ALIAS,
) -> str:
    """Log the fitted pipeline in the active run, register it, tag it, and set the alias.

    Returns the new model version number.
    """
    example = X_example.head(5)
    signature = infer_signature(example, pipeline.predict_proba(example)[:, 1])
    info = mlflow.sklearn.log_model(
        pipeline,
        name="model",
        signature=signature,
        input_example=example,
        registered_model_name=MODEL_NAME,
        skops_trusted_types=TRUSTED_TYPES,
    )
    version = str(info.registered_model_version)
    client = MlflowClient()
    for key, value in {"threshold": f"{threshold:.6f}", **(tags or {})}.items():
        client.set_model_version_tag(MODEL_NAME, version, key, str(value))
    if alias:
        client.set_registered_model_alias(MODEL_NAME, alias, version)
    return version
