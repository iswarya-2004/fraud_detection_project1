"""Phase 9 end to end on SQLite: API -> stored features -> jobs -> reports -> /metrics."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from prometheus_client import REGISTRY

from api_support import HEADERS, db_session, payload
from conftest import CATEGORIES, make_processed_xy
from fraud.db.models import Prediction
from fraud.monitoring import jobs
from fraud.monitoring.reference import build_reference, load_reference, save_reference

WEEK_END = datetime(2019, 3, 8)


def _batch(n: int, seed: int = 0, amount_scale: float = 1.0) -> list[dict]:
    """`n` transactions on 10 cards, spread over the week before WEEK_END."""
    rng = np.random.default_rng(seed)
    times = pd.Timestamp("2019-03-01") + pd.to_timedelta(np.sort(rng.uniform(0, 7, n)), unit="D")
    return [
        payload(
            cc_num=str(4532015112830360 + i % 10),
            trans_time=t.isoformat(),
            amount=round(float(rng.uniform(1, 150)) * amount_scale, 2),
            category=str(rng.choice(CATEGORIES)),
        )
        for i, t in enumerate(times)
    ]


@pytest.fixture
def reference(bundle, tmp_path):
    X, _ = make_processed_xy()
    df, meta = build_reference(bundle, X, n=400)
    path = tmp_path / "reference.parquet"
    save_reference(df, meta, path)
    return path


def _metric(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def test_reference_round_trip_keeps_metadata(bundle, reference) -> None:
    df, meta = load_reference(reference)
    assert list(df.columns) == bundle.feature_columns + ["score"]
    assert meta["model_version"] == "7" and meta["threshold"] == 0.4
    assert meta["categorical"] == ["category"] and meta["rows"] == 400
    assert df["score"].between(0, 1).all()


def test_a_plain_parquet_file_is_not_a_reference(tmp_path) -> None:
    path = tmp_path / "x.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="not a drift reference"):
        load_reference(path)


def test_predict_stores_features_and_counts_metrics(client, settings, bundle) -> None:
    before_all = sum(
        _metric("fraud_predictions_total", {"decision": d, "model_version": "7"})
        for d in ("approve", "review", "block")
    )
    r = client.post("/v1/predict", json=payload(), headers=HEADERS)
    assert r.status_code == 200
    after_all = sum(
        _metric("fraud_predictions_total", {"decision": d, "model_version": "7"})
        for d in ("approve", "review", "block")
    )
    assert after_all == before_all + 1

    with db_session(settings) as s:
        stored = s.query(Prediction).one()
    assert list(stored.features) == bundle.feature_columns
    assert stored.features["amt"] == 812.5 and stored.features["category"] == "shopping_net"


def test_metrics_page_uses_route_templates_not_raw_paths(client) -> None:
    pid = client.post("/v1/predict", json=payload(), headers=HEADERS).json()["prediction_id"]
    client.post(
        f"/v1/feedback/{pid}", json={"is_fraud": True, "source": "analyst"}, headers=HEADERS
    )
    client.get("/no/such/page")

    text = client.get("/metrics").text
    assert 'route="/v1/predict"' in text
    assert 'route="/v1/feedback/{prediction_id}"' in text
    assert pid not in text  # an ID in a label = one new time series per request
    assert 'route="unmatched"' in text
    assert "fraud_model_loaded 1.0" in text
    assert 'fraud_model_info{model_version="7"} 1.0' in text
    assert 'fraud_scoring_stage_seconds_count{stage="model_and_shap"}' in text
    # No report yet: only the (empty) timestamp family, no drift numbers.
    assert "fraud_drift_share_drifted" not in text


def test_metrics_need_no_api_key_and_are_not_in_the_api_docs(client) -> None:
    assert client.get("/metrics").status_code == 200
    assert "/metrics" not in client.get("/openapi.json").json()["paths"]


def test_drift_job_report_endpoint_and_metrics(client, settings, reference, monkeypatch) -> None:
    assert (
        client.get(
            "/v1/monitoring/reports/latest", params={"kind": "drift"}, headers=HEADERS
        ).status_code
        == 404
    )
    r = client.post("/v1/predict/batch", json={"transactions": _batch(120)}, headers=HEADERS)
    assert r.status_code == 200

    ref, meta = load_reference(reference)
    with db_session(settings) as s:
        report = jobs.run_drift(s, ref, meta, WEEK_END, days=7, min_rows=100)
    assert report.status in ("ok", "alert") and report.summary["n_current"] == 120
    assert report.summary["n_features"] == len(meta["features"])
    assert not report.summary["version_mismatch"]
    assert report.summary["prediction"]["flag_rate_ratio_prev"] is None  # no earlier week

    body = client.get(
        "/v1/monitoring/reports/latest", params={"kind": "drift"}, headers=HEADERS
    ).json()
    assert body["kind"] == "drift" and body["summary"]["n_current"] == 120
    summary = client.get("/v1/monitoring/summary", params={"days": 90}, headers=HEADERS).json()
    assert summary["drift"]["share_drifted"] == report.summary["share_drifted"]

    text = client.get("/metrics").text
    assert "fraud_drift_share_drifted" in text
    assert 'fraud_drift_feature_statistic{feature="amt",method="wasserstein_normed"}' in text
    assert 'fraud_monitoring_report_timestamp_seconds{kind="drift"}' in text


def test_amount_shift_is_detected(client, settings, reference) -> None:
    client.post(
        "/v1/predict/batch", json={"transactions": _batch(150, amount_scale=4)}, headers=HEADERS
    )
    ref, meta = load_reference(reference)
    with db_session(settings) as s:
        report = jobs.run_drift(s, ref, meta, WEEK_END, days=7, min_rows=100)
    assert "amt" in report.summary["drifted_features"]


def test_drift_job_without_enough_rows(client, settings, reference) -> None:
    ref, meta = load_reference(reference)
    with db_session(settings) as s:
        report = jobs.run_drift(s, ref, meta, WEEK_END, days=7, min_rows=100)
    assert report.status == "insufficient_data"
    text = client.get("/metrics").text
    assert "fraud_drift_share_drifted" not in text  # nothing judged, nothing to alert on


def test_performance_job_from_feedback(client, settings) -> None:
    preds = client.post(
        "/v1/predict/batch", json={"transactions": _batch(40, seed=3)}, headers=HEADERS
    ).json()["predictions"]
    # A chargeback on one approved transaction, an analyst label on every flagged one.
    approved = [p for p in preds if p["decision"] == "approve"]
    flagged = [p for p in preds if p["decision"] != "approve"]
    labels = [(approved[0]["prediction_id"], True, "chargeback")] + [
        (p["prediction_id"], True, "analyst") for p in flagged
    ]
    for pid, is_fraud, source in labels:
        client.post(
            f"/v1/feedback/{pid}", json={"is_fraud": is_fraud, "source": source}, headers=HEADERS
        )

    with db_session(settings) as s:
        report = jobs.run_performance(
            s, datetime(2019, 6, 1), weeks=20, label_delay_days=30, min_frauds=1
        )
    week = report.summary["latest_mature_week"]
    assert week["missed_fraud"] == 1 and week["caught_fraud"] == len(flagged)
    assert week["recall"] == pytest.approx(len(flagged) / (len(flagged) + 1), abs=1e-4)

    text = client.get("/metrics").text
    assert "fraud_performance_recall" in text


def test_jobs_cli(settings, reference, client, monkeypatch, capsys) -> None:
    client.post("/v1/predict/batch", json={"transactions": _batch(120)}, headers=HEADERS)
    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    code = jobs.main(
        [
            "all",
            "--reference",
            str(reference),
            "--now",
            "2019-03-08",
            "--min-rows",
            "100",
            "--label-delay-days",
            "0",
            "--min-frauds",
            "1",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "drift [" in out and "120 rows" in out
    assert "performance [" in out and "2019-02-25" in out
