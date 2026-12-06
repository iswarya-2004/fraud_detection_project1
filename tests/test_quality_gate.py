"""The CI model quality gate (Step 7.2), on synthetic raw data."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from conftest import make_raw
from fraud.data.validate import TIME_COL
from fraud.training import quality_gate as gate
from fraud.training.register import CHAMPION_ALIAS, MODEL_NAME


def test_card_sample_keeps_whole_cards_and_is_stable() -> None:
    cards = pd.Series(np.repeat(np.arange(4_000_000_000, 4_000_010_000), 3))  # 10k cards x3
    chosen = gate.card_in_sample(cards, 25)
    per_card = chosen.groupby(cards).agg(["min", "max"])
    assert (per_card["min"] == per_card["max"]).all()  # all-or-nothing per card
    assert chosen.equals(gate.card_in_sample(cards, 25))  # same on every run
    assert 0.23 < chosen.mean() < 0.27
    assert gate.card_in_sample(cards, 25).le(gate.card_in_sample(cards, 50)).all()  # nested


@pytest.mark.parametrize(
    ("pr_auc", "passes"),
    [(0.95, True), (0.94, True), (0.9399, False), (0.99, True)],
)
def test_judge_uses_reference_minus_tolerance(pr_auc: float, passes: bool) -> None:
    ok, message = gate.judge(pr_auc, reference=0.95, tolerance=0.01)
    assert ok is passes
    assert message.startswith("PASS" if passes else "FAIL")


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Synthetic raw data, a small recipe, and a config file, all in tmp_path."""
    raw = make_raw(n=900)
    raw[TIME_COL] = pd.to_datetime(raw[TIME_COL])  # as load_raw returns it
    monkeypatch.setattr(gate, "load_raw", lambda raw_dir: raw)
    recipe = {
        "model": "lgbm",
        "imbalance": "weights",
        "drop": [],
        "params": {"n_estimators": 30, "min_child_samples": 5},
    }
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe))
    monkeypatch.setattr(gate, "RECIPE_PATH", recipe_path)
    config = tmp_path / "gate.json"

    def write_config(reference: float) -> str:
        body = {"card_share_pct": 70, "tolerance": 0.01, "reference": {"pr_auc": reference}}
        config.write_text(json.dumps(body))
        return str(config)

    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.chdir(tmp_path)  # MLflow writes ./mlruns for new experiments
    return write_config, summary, tmp_path


def test_gate_passes_and_reports(isolated) -> None:
    write_config, summary, tmp_path = isolated
    report = tmp_path / "metrics.json"
    assert gate.main(["--config", write_config(0.0), "--report", str(report)]) == 0
    metrics = json.loads(report.read_text())
    assert 0 < metrics["pr_auc"] <= 1 and metrics["frauds"]["valid"] > 0
    assert "**PASS" in summary.read_text(encoding="utf-8")


def test_gate_fails_on_regression(isolated) -> None:
    write_config, summary, _ = isolated
    assert gate.main(["--config", write_config(1.5)]) == 1  # unreachable reference
    assert "**FAIL" in summary.read_text(encoding="utf-8")


def test_update_reference_rewrites_config(isolated) -> None:
    write_config, _, _ = isolated
    path = write_config(0.123)
    assert gate.main(["--config", path, "--update-reference"]) == 0
    reference = json.loads(Path(path).read_text())["reference"]
    assert reference["pr_auc"] != 0.123 and "measured_on" in reference


def test_gate_registers_model_with_threshold(isolated) -> None:
    write_config, _, tmp_path = isolated
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    try:
        assert gate.main(["--config", write_config(0.0), "--register-uri", uri]) == 0
        mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
        assert 0 < float(mv.tags["threshold"]) < 1
        assert mv.tags["source"].startswith("ci-quality-gate")
    finally:
        mlflow.set_tracking_uri(None)
