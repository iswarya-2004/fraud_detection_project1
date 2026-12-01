"""Step 3.1: MLflow experiment tracking.

By default runs are stored locally: metadata in ``mlflow.db`` (SQLite) and artifacts in
``mlruns/``, both at the project root and git-ignored. To browse them:

    mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000

then open http://127.0.0.1:5000. To log to a running server instead, set the
environment variable MLFLOW_TRACKING_URI=http://127.0.0.1:5000.
"""

from __future__ import annotations

import os

import mlflow

from fraud.data.load import PROJECT_ROOT

EXPERIMENT = "fraud-detection"
DEFAULT_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
ARTIFACT_ROOT = (PROJECT_ROOT / "mlruns").as_uri()


def setup_mlflow(experiment: str = EXPERIMENT) -> str:
    """Point MLflow at the tracking store and select (or create) the experiment."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        artifact_location = ARTIFACT_ROOT if uri.startswith("sqlite") else None
        mlflow.create_experiment(experiment, artifact_location=artifact_location)
    mlflow.set_experiment(experiment)
    return uri
