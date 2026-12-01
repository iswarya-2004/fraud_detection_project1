"""End-to-end run of the final-evaluation script on synthetic data in a temp folder."""

import json
import sys
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from fraud.training import evaluate
from fraud.training.register import CHAMPION_ALIAS, MODEL_NAME


@pytest.fixture
def isolated(processed_xy, tmp_path: Path, monkeypatch):
    X, y = processed_xy
    splits = {
        "train": (X.iloc[:400], y.iloc[:400]),
        "valid": (X.iloc[400:500].reset_index(drop=True), y.iloc[400:500].reset_index(drop=True)),
        "test": (X.iloc[500:].reset_index(drop=True), y.iloc[500:].reset_index(drop=True)),
    }
    config = tmp_path / "best_params_lgbm.json"
    config.write_text(
        json.dumps(
            {
                "model": "lgbm",
                "imbalance": "weights",
                "drop": ["day_of_week"],
                "params": {"n_estimators": 30, "min_child_samples": 5},
                "cv_pr_auc_mean": 0.5,
            }
        )
    )
    figs = tmp_path / "figures"
    figs.mkdir()

    def fake_setup() -> None:
        mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
        mlflow.create_experiment("t", artifact_location=(tmp_path / "art").as_uri())
        mlflow.set_experiment("t")

    monkeypatch.setattr(evaluate, "load_xy", lambda split: splits[split])
    monkeypatch.setattr(evaluate, "best_params_path", lambda model: config)
    monkeypatch.setattr(evaluate, "FIG_DIR", figs)
    monkeypatch.setattr(evaluate, "REPORT_PATH", tmp_path / "reports" / "final.json")
    monkeypatch.setattr(evaluate, "setup_mlflow", fake_setup)
    monkeypatch.setattr(sys, "argv", ["evaluate", "--model", "lgbm", "--fp-cost", "10"])
    yield tmp_path, figs
    mlflow.set_tracking_uri(None)


def test_final_evaluation_end_to_end(isolated) -> None:
    tmp_path, figs = isolated
    evaluate.main()

    report = json.loads((tmp_path / "reports" / "final.json").read_text())
    assert 0 <= report["threshold"] <= 1
    for split in ("valid", "test"):
        assert 0 <= report[split]["pr_auc"] <= 1
        assert set(report[split]["at_threshold"]) >= {"precision", "recall", "fpr"}
    assert set(report["fairness_valid"]) == {"gender", "age_band"}
    assert report["registered_version"] == "1"
    assert {p.name for p in figs.iterdir()} == {
        "model_pr_calibration.png",
        "model_cost_confusion.png",
        "model_shap_beeswarm.png",
        "model_shap_waterfall.png",
    }

    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert float(mv.tags["threshold"]) == pytest.approx(report["threshold"], abs=1e-6)
