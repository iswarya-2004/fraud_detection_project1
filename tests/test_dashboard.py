"""The dashboard: its API client (against the real API app), charts, and every page.

Pages run headless with Streamlit's AppTest, wired to the real FastAPI app (tiny model,
SQLite), so a page test exercises page -> client -> API -> database.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from api_support import HEADERS, payload
from fraud.dashboard import charts, selfcheck
from fraud.dashboard import client as client_module
from fraud.dashboard.client import ApiClient, ApiError

DASHBOARD = Path(__file__).resolve().parents[1] / "src" / "fraud" / "dashboard"


@pytest.fixture
def api(client) -> ApiClient:
    """A dashboard client whose HTTP calls go to the in-process test API."""
    client.headers.update(HEADERS)
    return ApiClient(client)


@pytest.fixture
def dashboard_api(api):
    client_module._override = api
    yield api
    client_module._override = None


# --- client <-> API contract ------------------------------------------------------------


def test_client_scores_lists_and_labels(api) -> None:
    pred = api.predict(payload(trans_time="2019-03-02T03:00:00"))
    assert set(pred) >= {"score", "decision", "top_features", "base_value", "log_odds"}

    everything = api.predictions()
    assert [p["prediction_id"] for p in everything] == [pred["prediction_id"]]

    label = api.feedback(pred["prediction_id"], is_fraud=True)
    assert label["is_fraud"] is True and label["source"] == "analyst"
    with pytest.raises(ApiError) as exc:
        api.feedback(pred["prediction_id"], is_fraud=False)
    assert exc.value.status == 409 and exc.value.code == "conflict"
    assert exc.value.request_id  # traceable in the API logs

    assert api.monitoring(7)["total"] == 1
    assert api.readiness()["status"] == "ready"


def test_client_reports_rejected_key(client) -> None:
    bad = ApiClient(client)  # no X-API-Key header
    with pytest.raises(ApiError) as exc:
        bad.model_info()
    assert exc.value.status == 401


def test_client_reports_unreachable_api() -> None:
    def refuse(request):
        raise httpx.ConnectError("connection refused")

    offline = ApiClient(httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://x"))
    with pytest.raises(ApiError) as exc:
        offline.readiness()
    assert exc.value.code == "unreachable" and exc.value.status is None


def test_readiness_503_is_an_answer_not_an_error() -> None:
    def not_ready(request):
        return httpx.Response(503, json={"status": "not_ready", "checks": {}})

    c = ApiClient(httpx.Client(transport=httpx.MockTransport(not_ready), base_url="http://x"))
    assert c.readiness()["status"] == "not_ready"


# --- charts -----------------------------------------------------------------------------


def test_waterfall_ends_exactly_at_the_model_output(api) -> None:
    pred = api.predict(payload())
    steps = charts.waterfall_steps(pred)
    assert steps[-1][0] == "All other features"
    total = pred["base_value"] + sum(c for _, c in steps)
    assert total == pytest.approx(pred["log_odds"], abs=1e-6)
    assert charts.sigmoid(pred["log_odds"]) == pytest.approx(pred["score"], abs=1e-5)
    fig = charts.shap_waterfall(pred)
    assert len(fig.data[0].x) == len(steps) + 2  # average + steps + this transaction


def test_feature_values_are_described_for_people() -> None:
    assert charts.label("amt_to_card_mean_ratio") == "Amount ÷ card's usual amount"
    assert charts.label("brand_new_feature") == "brand_new_feature"
    assert charts.describe_value("is_night", 1) == "yes"
    assert charts.describe_value("hours_since_prev_txn", None) == "none (first transaction)"
    assert charts.describe_value("amt", 1234.5) == "1,234.50"


def test_other_charts_build() -> None:
    daily = [
        {
            "date": "2021-01-01",
            "count": 3,
            "approve": 1,
            "review": 1,
            "block": 1,
            "p95_latency_ms": 80.0,
        }
    ]
    bins = [{"bin_start": i / 20, "bin_end": (i + 1) / 20, "count": i} for i in range(20)]
    assert len(charts.daily_volume(daily).data) == 3
    assert charts.score_histogram(bins, 0.4, 0.97).layout.yaxis.type == "log"
    assert charts.latency_trend(daily, 100).data[0].y == (80.0,)
    assert charts.score_gauge(0.5, 0.4, 0.97).data[0].value == 0.5
    reasons = [{"feature": "amt", "value": 10.0, "contribution": -0.5}]
    assert charts.reasons_bar(reasons).data[0].marker.color == (charts.LOWERS_RISK,)


# --- pages ------------------------------------------------------------------------------


def run_page(path: Path) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_home_page_shows_model_and_thresholds(dashboard_api) -> None:
    at = run_page(DASHBOARD / "Home.py")
    values = {m.label: m.value for m in at.metric}
    assert values["API"] == "ready" and values["Model"] == "fraud-detector v7"
    assert values["Review at score ≥"] == "0.400"


def test_score_page_scores_and_explains(dashboard_api) -> None:
    at = run_page(DASHBOARD / "pages" / "1_Score.py")
    at.button[0].click().run()  # the form's "Score" button
    assert not at.exception, at.exception
    prediction = at.session_state["last_prediction"]
    assert 0 <= prediction["score"] <= 1
    assert any("Decision:" in m.value for m in at.markdown)
    assert dashboard_api.predictions()[0]["prediction_id"] == prediction["prediction_id"]


def test_score_page_explains_rejected_input(dashboard_api) -> None:
    at = run_page(DASHBOARD / "pages" / "1_Score.py")
    at.text_input[0].set_value("12-34")  # not a card number
    at.button[0].click().run()
    assert at.error and "rejected the input" in at.error[0].value
    assert "cc_num" in at.error[0].value  # the analyst is told which field is wrong


def test_review_queue_labels_a_transaction(dashboard_api, settings) -> None:
    from test_reports import add_prediction

    pid = add_prediction(settings, 0.6, "review")
    at = run_page(DASHBOARD / "pages" / "2_Review_Queue.py")
    fraud_button = next(b for b in at.button if b.key == f"fraud-{pid}")
    fraud_button.click().run()
    assert not at.exception, at.exception
    assert at.success and "as fraud" in at.success[0].value
    assert dashboard_api.predictions(decision="review", unlabelled=True) == []
    assert any("Nothing to label" in i.value for i in at.info)


def test_monitoring_page(dashboard_api, settings) -> None:
    from test_reports import add_prediction

    add_prediction(settings, 0.02, "approve", latency_ms=40)
    add_prediction(settings, 0.7, "review", label=True, latency_ms=90)
    at = run_page(DASHBOARD / "pages" / "3_Monitoring.py")
    values = {m.label: m.value for m in at.metric}
    assert values["Predictions"] == "2" and values["Review rate"] == "50.00%"


def test_monitoring_page_when_empty(dashboard_api) -> None:
    at = run_page(DASHBOARD / "pages" / "3_Monitoring.py")
    assert any("No predictions" in i.value for i in at.info)


def _save_reports(settings) -> None:
    from datetime import datetime

    from api_support import db_session
    from fraud.db.models import MonitoringReport
    from fraud.monitoring.performance import week_metrics
    from test_performance import _week

    feature = {"method": "wasserstein_normed", "threshold": 0.1, "reference": {}, "current": {}}
    drift = {
        "n_reference": 5000,
        "n_current": 1200,
        "min_rows": 1000,
        "status": "alert",
        "n_features": 2,
        "n_drifted": 1,
        "share_drifted": 0.5,
        "dataset_drift": True,
        "drifted_features": ["amt"],
        "features": [
            {**feature, "feature": "amt", "statistic": 0.4, "drifted": True},
            {**feature, "feature": "age", "statistic": 0.02, "drifted": False},
        ],
        "prediction": {
            "score_statistic": 0.05,
            "score_drifted": False,
            "flag_rate": 0.012,
            "reference_flag_rate": 0.0057,
            "previous_flag_rate": 0.01,
            "flag_rate_ratio_prev": 1.2,
        },
        "reference_model_version": "6",
        "current_model_versions": ["7"],
        "version_mismatch": True,
    }
    week = {"week_start": "2026-01-05", "status": "ok", **week_metrics(_week())}
    performance = {
        "label_delay_days": 30,
        "min_frauds": 5,
        "recall_alert_below": 0.7,
        "weeks": [
            week,
            {"week_start": "2026-02-02", "status": "pending", "scored": 10, "labelled": 0},
        ],
        "latest_mature_week": week,
        "status": "ok",
    }
    with db_session(settings) as s:
        for kind, summary in (("drift", drift), ("performance", performance)):
            s.add(
                MonitoringReport(
                    kind=kind,
                    window_start=datetime(2026, 1, 1),
                    window_end=datetime(2026, 1, 8),
                    status=summary["status"],
                    summary=summary,
                )
            )
        s.commit()


def test_monitoring_page_shows_weekly_reports(dashboard_api, settings) -> None:
    from test_reports import add_prediction

    add_prediction(settings, 0.02, "approve")
    assert dashboard_api.latest_report("drift") is None  # 404 = "not run yet", not an error
    _save_reports(settings)
    assert dashboard_api.latest_report("drift")["status"] == "alert"

    at = run_page(DASHBOARD / "pages" / "3_Monitoring.py")
    assert not at.exception, at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Features drifted"] == "1 / 2"
    assert values["Flag rate vs previous window"] == "1.20x"
    warnings = " ".join(w.value for w in at.warning)
    assert "Drift alert" in warnings and "rebuild the reference" in warnings
    table = at.dataframe[0].value
    assert list(table["status"]) == ["ok", "pending"] and table["recall"].iloc[0] == 0.75


def test_monitoring_page_before_the_jobs_ran(dashboard_api, settings) -> None:
    from test_reports import add_prediction

    add_prediction(settings, 0.02, "approve")
    at = run_page(DASHBOARD / "pages" / "3_Monitoring.py")
    infos = " ".join(i.value for i in at.info)
    assert "No drift report yet" in infos and "No performance report yet" in infos


def test_pages_explain_an_unreachable_api(monkeypatch) -> None:
    def refuse(request):
        raise httpx.ConnectError("refused")

    offline = ApiClient(httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://x"))
    monkeypatch.setattr(client_module, "_override", offline)
    for page in [DASHBOARD / "Home.py", *sorted((DASHBOARD / "pages").glob("*.py"))]:
        at = run_page(page)
        if page.name == "1_Score.py":  # calls the API only when the form is submitted
            at.button[0].click().run()
        assert at.error and "Cannot reach the API" in at.error[0].value, page.name


# --- container self-check (run inside the dashboard container by the smoke test) -------


def test_selfcheck_passes_against_a_ready_api(dashboard_api, capsys) -> None:
    assert selfcheck.main() == 0
    assert "OK dashboard" in capsys.readouterr().out


def test_selfcheck_fails_on_a_wrong_key(client, monkeypatch, capsys) -> None:
    client.headers.update({"X-API-Key": "wrong-key"})
    monkeypatch.setattr(client_module, "_override", ApiClient(client))
    assert selfcheck.main() == 1
    assert "FAIL" in capsys.readouterr().out


def test_selfcheck_fails_when_api_not_ready(monkeypatch, capsys) -> None:
    def not_ready(request):
        body = {"status": "not_ready", "checks": {"model": "not_loaded", "database": "ok"}}
        return httpx.Response(503, json=body)

    offline = ApiClient(httpx.Client(transport=httpx.MockTransport(not_ready), base_url="http://x"))
    monkeypatch.setattr(client_module, "_override", offline)
    assert selfcheck.main() == 1
    assert "not ready" in capsys.readouterr().out
