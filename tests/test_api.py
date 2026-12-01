"""API tests with FastAPI's TestClient: a tiny model, SQLite instead of Postgres.

Real-Postgres tests live in test_postgres_integration.py.
"""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from fraud.api.main import create_app
from fraud.db.models import Base, Feedback, Prediction, Transaction
from fraud.serving.features import hash_card
from fraud.serving.model import make_bundle
from fraud.settings import Settings

KEY = "test-key-1"
HEADERS = {"X-API-Key": KEY}
CARD = "4532015112830366"
SALT = "test-salt"


def payload(**overrides) -> dict:
    body = {
        "cc_num": CARD,
        "trans_time": "2019-03-01T23:30:00",
        "amount": 812.5,
        "merchant": "Some Shop",
        "category": "shopping_net",
        "lat": 40.0,
        "long": -75.0,
        "merch_lat": 40.5,
        "merch_long": -75.5,
        "dob": "1980-05-05",
    }
    body.update(overrides)
    return body


def make_settings(
    tmp_path: Path, database_url: str | None = None, api_keys: str = f"{KEY}, test-key-2"
) -> Settings:
    return Settings(
        _env_file=None,  # never read the developer's real .env in tests
        database_url=database_url or f"sqlite:///{(tmp_path / 'api.db').as_posix()}",
        api_keys=api_keys,
        card_hash_salt=SALT,
        fallback_log_path=tmp_path / "fallback.jsonl",
        log_level="WARNING",
    )


@pytest.fixture
def bundle(fitted_tree_pipeline):
    return make_bundle(fitted_tree_pipeline, "fraud-detector", "7", 0.4, 0.9)


@pytest.fixture
def settings(tmp_path) -> Settings:
    s = make_settings(tmp_path)
    Base.metadata.create_all(create_engine(s.database_url))  # Alembic's job in production
    return s


@pytest.fixture
def client(settings, bundle):
    app = create_app(settings, model_loader=lambda _: bundle)
    with TestClient(app) as c:  # `with` runs the startup (lifespan) code
        yield c


def db_session(settings: Settings) -> Session:
    return Session(create_engine(settings.database_url))


# --- health ---------------------------------------------------------------------------


def test_liveness_needs_no_key(client) -> None:
    r = client.get("/health/live")
    assert r.status_code == 200 and r.json() == {"status": "alive"}


def test_ready_when_model_and_db_ok(client) -> None:
    r = client.get("/health/ready")
    assert r.status_code == 200
    assert r.json()["checks"] == {"model": "ok", "database": "ok"}
    assert r.json()["model_version"] == "7"


def test_not_ready_and_503_when_model_fails_to_load(settings) -> None:
    def broken_loader(_):
        raise RuntimeError("registry unreachable")

    with TestClient(create_app(settings, model_loader=broken_loader)) as c:
        assert c.get("/health/live").status_code == 200  # alive: don't restart...
        ready = c.get("/health/ready")
        assert ready.status_code == 503  # ...but not ready: don't send traffic
        assert ready.json()["checks"]["model"] == "not_loaded"
        r = c.post("/v1/predict", json=payload(), headers=HEADERS)
        assert r.status_code == 503 and r.json()["error"]["code"] == "service_unavailable"


# --- auth -----------------------------------------------------------------------------


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_predict_requires_a_valid_key(client, headers) -> None:
    r = client.post("/v1/predict", json=payload(), headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    assert r.headers["WWW-Authenticate"] == "APIKey"


def test_any_configured_key_works(client) -> None:
    r = client.post("/v1/predict", json=payload(), headers={"X-API-Key": "test-key-2"})
    assert r.status_code == 200


def test_no_configured_keys_rejects_everything(tmp_path, bundle) -> None:
    s = make_settings(tmp_path, api_keys="")
    with TestClient(create_app(s, model_loader=lambda _: bundle)) as c:
        assert c.post("/v1/predict", json=payload(), headers=HEADERS).status_code == 401


# --- predict --------------------------------------------------------------------------


def test_predict_returns_score_decision_and_reasons(client) -> None:
    r = client.post("/v1/predict", json=payload(), headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["score"] <= 1
    expected = "block" if body["score"] >= 0.9 else "review" if body["score"] >= 0.4 else "approve"
    assert body["decision"] == expected
    assert body["model_name"] == "fraud-detector" and body["model_version"] == "7"
    assert (body["threshold"], body["block_threshold"]) == (0.4, 0.9)
    assert len(body["top_features"]) == 5
    assert {"feature", "value", "contribution"} == set(body["top_features"][0])
    assert body["history_available"] is True
    assert body["request_id"] == r.headers["X-Request-ID"]
    uuid.UUID(body["prediction_id"])


def test_predict_is_deterministic(client) -> None:
    scores = {client.post("/v1/predict", json=payload(), headers=HEADERS).json()["score"]}
    # Same input, but the first call is now this card's history; use another card.
    other = [
        client.post("/v1/predict", json=payload(cc_num=f"55555555555{i}"), headers=HEADERS).json()[
            "score"
        ]
        for i in range(2)
    ]
    assert len(scores) == 1 and other[0] == other[1]


def test_merchant_name_does_not_change_the_score(client) -> None:
    a = client.post("/v1/predict", json=payload(cc_num="11111111111"), headers=HEADERS)
    b = client.post(
        "/v1/predict", json=payload(cc_num="22222222222", merchant="Other"), headers=HEADERS
    )
    assert a.json()["score"] == b.json()["score"]  # invariance: merchant is not a feature


def test_client_request_id_is_echoed(client) -> None:
    r = client.post("/v1/predict", json=payload(), headers={**HEADERS, "X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123" and r.json()["request_id"] == "abc-123"


def test_unsafe_request_id_is_replaced(client) -> None:
    r = client.get("/health/live", headers={"X-Request-ID": "bad id\nwith newline"})
    assert r.headers["X-Request-ID"] != "bad id\nwith newline"


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"amount": -5}, "amount"),
        ({"amount": 0}, "amount"),
        ({"category": "crypto"}, "category"),
        ({"cc_num": "1234"}, "cc_num"),
        ({"cc_num": "4532-0151-1283"}, "cc_num"),
        ({"lat": 123}, "lat"),
        ({"trans_time": "2019-03-01T23:30:00+02:00"}, "trans_time"),  # must be local time
        ({"dob": "2030-01-01"}, None),
        ({"unexpected": 1}, "unexpected"),
    ],
)
def test_invalid_input_returns_422_without_echoing_it(client, overrides, field) -> None:
    r = client.post("/v1/predict", json=payload(**overrides), headers=HEADERS)
    assert r.status_code == 422
    error = r.json()["error"]
    assert error["code"] == "validation_error" and error["request_id"]
    if field:
        assert any(field in d["loc"] for d in error["details"])
    assert CARD not in r.text  # the card number is never echoed back


def test_missing_field_returns_422(client) -> None:
    body = payload()
    del body["amount"]
    assert client.post("/v1/predict", json=body, headers=HEADERS).status_code == 422


def test_amount_is_rounded_to_cents(client, settings) -> None:
    client.post("/v1/predict", json=payload(amount=10.006), headers=HEADERS)
    with db_session(settings) as s:
        assert s.scalars(select(Transaction.amount)).one() == pytest.approx(10.01)


# --- batch ----------------------------------------------------------------------------


def test_batch_scores_every_transaction(client) -> None:
    txns = [payload(), payload(cc_num="5105105105105100", amount=12.0)]
    r = client.post("/v1/predict/batch", json={"transactions": txns}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2 and len(body["predictions"]) == 2
    assert len({p["prediction_id"] for p in body["predictions"]}) == 2


@pytest.mark.parametrize("n", [0, 1001])
def test_batch_size_limits(client, n) -> None:
    r = client.post("/v1/predict/batch", json={"transactions": [payload()] * n}, headers=HEADERS)
    assert r.status_code == 422


# --- persistence ----------------------------------------------------------------------


def test_prediction_is_stored_without_the_card_number(client, settings) -> None:
    r = client.post(
        "/v1/predict", json=payload(), headers={**HEADERS, "X-Request-ID": "req-1"}
    ).json()
    with db_session(settings) as s:
        pred = s.get(Prediction, uuid.UUID(r["prediction_id"]))
        txn = s.get(Transaction, pred.transaction_id)
    assert pred.score == pytest.approx(r["score"], abs=1e-6)
    assert pred.decision == r["decision"] and pred.model_version == "7"
    assert pred.request_id == "req-1" and pred.latency_ms > 0
    assert txn.cc_num_hash == hash_card(CARD, SALT)
    assert "cc_num" not in txn.payload and CARD not in json.dumps(txn.payload)


def test_stored_transaction_becomes_card_history(client, settings) -> None:
    """The velocity query finds the card's earlier, stored transactions (and only them)."""
    from datetime import datetime

    from fraud.db.repository import card_history

    client.post("/v1/predict", json=payload(amount=100.0), headers=HEADERS)
    second = client.post(
        "/v1/predict",
        json=payload(trans_time="2019-03-01T23:45:00", amount=40.0),
        headers=HEADERS,
    ).json()
    assert second["history_available"] is True
    card = hash_card(CARD, SALT)
    day = datetime(2019, 3, 1)
    with db_session(settings) as s:
        before_second, _ = card_history(s, [card], since=day, until=datetime(2019, 3, 1, 23, 44))
        recent, prior = card_history(
            s, [card], since=datetime(2019, 3, 1, 23, 40), until=datetime(2019, 3, 2)
        )
        other, other_prior = card_history(
            s, [hash_card("4000000000000002", SALT)], since=day, until=datetime(2019, 3, 2)
        )
    assert before_second["amount"].tolist() == [100.0]
    # Older than `since`: only a per-card summary comes back (count, sum, latest time).
    assert recent["amount"].tolist() == [40.0]
    assert prior.loc[card, "prior_count"] == 1 and prior.loc[card, "prior_sum"] == 100.0
    assert prior.loc[card, "prior_last_time"] == datetime(2019, 3, 1, 23, 30)
    assert other.empty and other_prior.empty


def test_scores_even_when_the_database_is_down(tmp_path, bundle, caplog) -> None:
    """NFR-3: no history (scored as a new card), records go to the fallback file."""
    unreachable = "sqlite:///" + (tmp_path / "missing-dir" / "db.sqlite").as_posix()
    s = make_settings(tmp_path, database_url=unreachable)
    with TestClient(create_app(s, model_loader=lambda _: bundle)) as c:
        r = c.post("/v1/predict", json=payload(), headers=HEADERS)
        assert r.status_code == 200
        assert r.json()["history_available"] is False
        assert c.get("/health/ready").status_code == 503
        fb = c.post(
            f"/v1/feedback/{r.json()['prediction_id']}", json={"is_fraud": True}, headers=HEADERS
        )
        assert fb.status_code == 503
    lines = s.fallback_log_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    assert record["prediction"]["id"] == r.json()["prediction_id"]
    assert CARD not in lines[0]


# --- feedback -------------------------------------------------------------------------


def test_feedback_flow(client, settings) -> None:
    pid = client.post("/v1/predict", json=payload(), headers=HEADERS).json()["prediction_id"]

    r = client.post(
        f"/v1/feedback/{pid}", json={"is_fraud": True, "source": "chargeback"}, headers=HEADERS
    )
    assert r.status_code == 201
    assert r.json()["is_fraud"] is True and r.json()["source"] == "chargeback"

    again = client.post(f"/v1/feedback/{pid}", json={"is_fraud": False}, headers=HEADERS)
    assert again.status_code == 409  # labels are not silently overwritten

    with db_session(settings) as s:
        labels = s.scalars(select(Feedback)).all()
    assert len(labels) == 1 and labels[0].is_fraud is True


def test_feedback_unknown_prediction_404(client) -> None:
    r = client.post(f"/v1/feedback/{uuid.uuid4()}", json={"is_fraud": True}, headers=HEADERS)
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


@pytest.mark.parametrize(
    "path, body",
    [
        ("/v1/feedback/not-a-uuid", {"is_fraud": True}),
        (f"/v1/feedback/{uuid.uuid4()}", {"is_fraud": True, "source": "guess"}),
        (f"/v1/feedback/{uuid.uuid4()}", {}),
    ],
)
def test_feedback_validation(client, path, body) -> None:
    assert client.post(path, json=body, headers=HEADERS).status_code == 422


def test_feedback_requires_key(client) -> None:
    r = client.post(f"/v1/feedback/{uuid.uuid4()}", json={"is_fraud": True})
    assert r.status_code == 401


# --- errors, model info, docs, logs ---------------------------------------------------


def test_unexpected_error_returns_safe_500(client, monkeypatch) -> None:
    from fraud.api.routers import predict as predict_module

    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(predict_module, "score_and_explain", boom)
    r = client.post("/v1/predict", json=payload(), headers=HEADERS)
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert r.json()["error"]["request_id"] == r.headers["X-Request-ID"]
    assert "secret internal detail" not in r.text and "Traceback" not in r.text


def test_unknown_route_uses_the_error_shape(client) -> None:
    r = client.get("/v1/nope", headers=HEADERS)
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_model_info(client) -> None:
    r = client.get("/v1/model", headers=HEADERS)
    assert r.json() == {
        "model_name": "fraud-detector",
        "model_version": "7",
        "threshold": 0.4,
        "block_threshold": 0.9,
    }


def test_openapi_docs_are_served(client) -> None:
    spec = client.get("/openapi.json").json()
    assert {"/v1/predict", "/v1/predict/batch", "/v1/feedback/{prediction_id}"} <= set(
        spec["paths"]
    )


def test_json_log_lines_carry_the_request_id() -> None:
    from fraud.api.observability import JsonFormatter, request_id_var

    token = request_id_var.set("rid-42")
    try:
        record = logging.LogRecord("fraud.api", logging.INFO, __file__, 1, "scored", None, None)
        record.latency_ms = 12.5
        line = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert line["message"] == "scored" and line["request_id"] == "rid-42"
    assert line["latency_ms"] == 12.5 and line["level"] == "INFO"
