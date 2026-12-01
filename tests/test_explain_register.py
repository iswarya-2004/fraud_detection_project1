from pathlib import Path

import mlflow
import numpy as np
import pytest
from mlflow import MlflowClient

from fraud.explain.shap_utils import global_importance, model_input, top_reasons, tree_shap
from fraud.training.models import build_model_pipeline
from fraud.training.register import CHAMPION_ALIAS, MODEL_NAME, log_and_register


@pytest.fixture
def fitted(processed_xy):
    X, y = processed_xy
    pipe = build_model_pipeline("lgbm", params={"n_estimators": 30, "min_child_samples": 5})
    return pipe.fit(X, y), X, y


def test_shap_values_add_up_to_model_output(fitted) -> None:
    pipe, X, _ = fitted
    exp = tree_shap(pipe, X.head(50))
    assert exp.values.shape == (50, model_input(pipe, X.head(1)).shape[1])
    # base value + sum of contributions = raw (log-odds) model output
    raw = pipe.steps[-1][1].predict(model_input(pipe, X.head(50)), raw_score=True)
    np.testing.assert_allclose(exp.base_values + exp.values.sum(axis=1), raw, atol=1e-6)


def test_global_importance_and_top_reasons(fitted) -> None:
    pipe, X, _ = fitted
    exp = tree_shap(pipe, X.head(100))
    share = global_importance(exp)
    assert share.sum() == pytest.approx(1.0)
    reasons = top_reasons(exp, row=0, k=3)
    assert list(reasons.columns) == ["feature", "value", "shap"]
    assert len(reasons) == 3
    assert reasons["shap"].abs().is_monotonic_decreasing


def test_register_sets_alias_and_threshold(fitted, tmp_path: Path) -> None:
    pipe, X, _ = fitted
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    exp_id = mlflow.create_experiment("test", artifact_location=(tmp_path / "art").as_uri())
    try:
        with mlflow.start_run(experiment_id=exp_id):
            version = log_and_register(pipe, X, threshold=0.4242, tags={"note": "test"})
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
        assert str(mv.version) == version
        assert mv.tags["threshold"] == "0.424200"
        loaded = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
        np.testing.assert_allclose(loaded.predict_proba(X.head(5)), pipe.predict_proba(X.head(5)))
    finally:
        mlflow.set_tracking_uri(None)
