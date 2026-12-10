"""Phase 10 shadow mode: the API scores with the challenger too, and the shadow report."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from api_support import HEADERS, db_session, payload
from fraud.api.main import create_app
from fraud.db.models import MonitoringReport, Prediction
from fraud.monitoring.jobs import run_shadow
from fraud.monitoring.shadow import shadow_report
from fraud.serving.model import make_bundle


@pytest.fixture
def shadow_bundle(fitted_tree_pipeline):
    # Same pipeline, different version and a LOWER threshold: decisions can differ.
    return make_bundle(fitted_tree_pipeline, "fraud-detector", "8", 0.01, 0.9)


def _app(settings, bundle, shadow_bundle, alias="challenger"):
    settings = settings.model_copy(update={"shadow_model_alias": alias})

    def loader(s):
        if s.model_alias == "challenger":
            if shadow_bundle is None:
                raise RuntimeError("no challenger in the registry")
            return shadow_bundle
        return bundle

    return create_app(settings, model_loader=loader)


def test_shadow_scores_are_stored_but_never_returned(settings, bundle, shadow_bundle) -> None:
    with TestClient(_app(settings, bundle, shadow_bundle)) as c:
        r = c.post("/v1/predict", json=payload(), headers=HEADERS)
        metrics_text = c.get("/metrics").text
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "7" and not any("shadow" in k for k in body)
    with db_session(settings) as s:
        row = s.execute(select(Prediction)).scalar_one()
    assert row.model_version == "7" and row.shadow_model_version == "8"
    assert row.shadow_score == pytest.approx(row.score)  # same pipeline, same features
    assert row.shadow_decision == "block" if row.score >= 0.9 else "review"  # threshold 0.01
    assert 'fraud_shadow_model_info{model_version="8"} 1.0' in metrics_text
    assert "fraud_shadow_predictions_total" in metrics_text


def test_without_shadow_alias_nothing_changes(client, settings) -> None:
    assert client.post("/v1/predict", json=payload(), headers=HEADERS).status_code == 200
    with db_session(settings) as s:
        row = s.execute(select(Prediction)).scalar_one()
    assert row.shadow_score is None and row.shadow_model_version is None


def test_missing_challenger_never_stops_serving(settings, bundle) -> None:
    with TestClient(_app(settings, bundle, None)) as c:
        assert c.get("/health/ready").status_code == 200
        assert c.post("/v1/predict", json=payload(), headers=HEADERS).status_code == 200


def test_broken_shadow_model_is_counted_and_rows_still_stored(
    settings, bundle, shadow_bundle, monkeypatch
) -> None:
    def boom(X):
        raise ValueError("bad challenger")

    monkeypatch.setattr(shadow_bundle.pipeline, "predict_proba", boom)
    with TestClient(_app(settings, bundle, shadow_bundle)) as c:
        assert c.post("/v1/predict", json=payload(), headers=HEADERS).status_code == 200
        assert "fraud_shadow_failures_total 1.0" in c.get("/metrics").text
    with db_session(settings) as s:
        row = s.execute(select(Prediction)).scalar_one()
    assert row.score is not None and row.shadow_score is None


# ---------- the report ----------

NOW = datetime(2020, 6, 1)


def _rows(n_weeks_old: int, frauds: int, legit: int, shadow_catches: int, champ_catches: int):
    """Rows `n_weeks_old` weeks before NOW. Frauds: approved ones were charged back."""
    t = NOW - timedelta(weeks=n_weeks_old)
    rows = []
    for i in range(frauds):
        champ = i < champ_catches
        shadow = i < shadow_catches
        rows.append(
            (t, "1", 0.9 if champ else 0.1, "review" if champ else "approve", "2",
             0.9 if shadow else 0.1, "review" if shadow else "approve", True)
        )  # fmt: skip
    for _ in range(legit):
        rows.append((t, "1", 0.05, "approve", "2", 0.05, "approve", None))
    cols = ["trans_time", "model_version", "score", "decision", "shadow_model_version",
            "shadow_score", "shadow_decision", "is_fraud"]  # fmt: skip
    return pd.DataFrame(rows, columns=cols)


def test_report_waits_for_mature_labels() -> None:
    r = shadow_report(_rows(1, 30, 1000, 30, 20), NOW)
    assert r["status"] == "insufficient_data" and r["mature_rows"] == 0
    assert r["live"]["scored"] == 1030 and r["live"]["only_shadow_flags"] == 10


def test_report_recommends_a_better_challenger() -> None:
    r = shadow_report(_rows(6, 30, 1000, 29, 25), NOW)
    assert r["status"] == "ok"
    assert r["labelled"]["shadow"]["recall"] > r["labelled"]["champion"]["recall"]
    assert "support promotion" in r["recommendation"]


def test_report_rejects_a_worse_challenger_and_too_few_frauds() -> None:
    worse = shadow_report(_rows(6, 30, 1000, 20, 28), NOW)
    assert worse["status"] == "alert" and "recall_not_worse" in worse["recommendation"]
    few = shadow_report(_rows(6, 5, 1000, 5, 5), NOW)
    assert few["status"] == "insufficient_data" and "5 confirmed frauds" in few["reason"]


def test_empty_window() -> None:
    assert shadow_report(_rows(6, 0, 0, 0, 0), NOW)["status"] == "insufficient_data"


def test_shadow_job_stores_a_report(settings, bundle, shadow_bundle) -> None:
    with TestClient(_app(settings, bundle, shadow_bundle)) as c:
        c.post("/v1/predict", json=payload(), headers=HEADERS)
        with db_session(settings) as s:
            report = run_shadow(s, datetime(2019, 3, 5))
            assert report.kind == "shadow" and report.model_version == "8"
            assert s.execute(select(MonitoringReport)).scalar_one().status == "insufficient_data"
        latest = c.get("/v1/monitoring/reports/latest?kind=shadow", headers=HEADERS)
    assert latest.status_code == 200 and latest.json()["summary"]["live"]["scored"] == 1
