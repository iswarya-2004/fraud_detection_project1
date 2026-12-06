"""Publishing the champion from one registry to another (Step 6.2).

Two throwaway SQLite registries stand in for "local" and "the container's MLflow".
"""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from conftest import make_processed_xy
from fraud.training import data, publish
from fraud.training.register import CHAMPION_ALIAS, MODEL_NAME, log_and_register


def registry(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


@pytest.fixture
def registries(tmp_path, monkeypatch, fitted_tree_pipeline):
    # MLflow puts artifacts of new experiments under ./mlruns: keep them in tmp_path.
    monkeypatch.chdir(tmp_path)
    X, y = make_processed_xy()
    monkeypatch.setattr(data, "load_xy", lambda split: (X, y))
    source, target = registry(tmp_path / "source.db"), registry(tmp_path / "target.db")
    mlflow.set_tracking_uri(source)
    exp = mlflow.create_experiment("train", artifact_location=(tmp_path / "src-art").as_uri())
    with mlflow.start_run(experiment_id=exp):
        log_and_register(fitted_tree_pipeline, X, threshold=0.4242, tags={"model_family": "lgbm"})
    yield source, target
    mlflow.set_tracking_uri(None)


def test_publish_copies_model_threshold_and_alias(registries) -> None:
    source, target = registries
    assert publish.main(["--source", source, "--target", target, "--check"]) == 0

    mlflow.set_tracking_uri(target)
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert mv.tags["threshold"] == "0.424200"
    assert mv.tags["model_family"] == "lgbm"
    assert mv.tags["published_from_version"] == "1"


def test_publish_refuses_a_model_without_threshold(registries, capsys) -> None:
    source, target = registries
    mlflow.set_tracking_uri(source)
    MlflowClient().delete_model_version_tag(MODEL_NAME, "1", "threshold")
    assert publish.main(["--source", source, "--target", target]) == 1
    assert "no threshold tag" in capsys.readouterr().err
