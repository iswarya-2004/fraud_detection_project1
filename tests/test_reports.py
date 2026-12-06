"""Phase 5 read endpoints (review queue, monitoring summary) and the summary maths."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from api_support import CARD, HEADERS, db_session
from fraud.db.models import Feedback, Prediction, Transaction
from fraud.monitoring.summary import summarize


def add_prediction(settings, score: float, decision: str, label: bool | None = None, **kw) -> str:
    """Insert a transaction + prediction (+ label) directly: deterministic queue contents."""
    with db_session(settings) as s:
        txn = Transaction(
            cc_num_hash="h",
            trans_time=datetime(2021, 1, 1, 23, 0),
            amount=kw.get("amount", 100.0),
            merchant="Shop",
            category="misc_net",
            payload={},
        )
        s.add(txn)
        s.flush()
        pred = Prediction(
            transaction_id=txn.id,
            model_name="fraud-detector",
            model_version="7",
            score=score,
            threshold=0.4,
            decision=decision,
            top_features=[{"feature": "amt", "value": 100.0, "contribution": 1.5}],
            history_available=kw.get("history_available", True),
            latency_ms=kw.get("latency_ms", 50.0),
            request_id="r",
        )
        s.add(pred)
        s.flush()
        if label is not None:
            s.add(Feedback(prediction_id=pred.id, is_fraud=label, source="analyst"))
        s.commit()
        return str(pred.id)


# --- review queue ------------------------------------------------------------------------


def test_review_queue_lists_unlabelled_reviews_highest_score_first(client, settings) -> None:
    low = add_prediction(settings, 0.5, "review")
    high = add_prediction(settings, 0.8, "review")
    add_prediction(settings, 0.7, "review", label=True)  # already labelled: not in the queue
    add_prediction(settings, 0.99, "block")
    add_prediction(settings, 0.01, "approve")

    r = client.get(
        "/v1/predictions", params={"decision": "review", "unlabelled": True}, headers=HEADERS
    )
    assert r.status_code == 200
    ids = [p["prediction_id"] for p in r.json()["predictions"]]
    assert ids == [high, low]
    first = r.json()["predictions"][0]
    assert first["amount"] == 100.0 and first["label"] is None
    assert first["top_features"][0]["feature"] == "amt"


def test_labelling_removes_an_item_from_the_queue(client, settings) -> None:
    pid = add_prediction(settings, 0.6, "review")
    client.post(f"/v1/feedback/{pid}", json={"is_fraud": False}, headers=HEADERS)
    queue = client.get("/v1/predictions?decision=review&unlabelled=true", headers=HEADERS).json()
    assert queue["count"] == 0
    everything = client.get("/v1/predictions", headers=HEADERS).json()["predictions"]
    assert everything[0]["label"] is False


def test_predictions_never_expose_the_card_number(client) -> None:
    client.post(
        "/v1/predict",
        json={
            "cc_num": CARD,
            "trans_time": "2019-03-01T23:30:00",
            "amount": 50.0,
            "merchant": "M",
            "category": "home",
            "lat": 40,
            "long": -75,
            "merch_lat": 40,
            "merch_long": -75,
            "dob": "1980-01-01",
        },
        headers=HEADERS,
    )
    r = client.get("/v1/predictions", headers=HEADERS)
    assert r.json()["count"] == 1
    assert CARD not in r.text and "cc_num" not in r.text


@pytest.mark.parametrize("query", ["decision=maybe", "limit=0", "limit=501", "unlabelled=perhaps"])
def test_predictions_query_validation(client, query) -> None:
    assert client.get(f"/v1/predictions?{query}", headers=HEADERS).status_code == 422


@pytest.mark.parametrize("path", ["/v1/predictions", "/v1/monitoring/summary"])
def test_read_endpoints_require_a_key(client, path) -> None:
    assert client.get(path).status_code == 401


# --- monitoring summary ---------------------------------------------------------------


def test_monitoring_summary_endpoint(client, settings) -> None:
    add_prediction(settings, 0.02, "approve", latency_ms=40)
    add_prediction(settings, 0.03, "approve", latency_ms=60, history_available=False)
    add_prediction(settings, 0.55, "review", label=True, latency_ms=80)
    add_prediction(settings, 0.98, "block", label=False, latency_ms=120)

    r = client.get("/v1/monitoring/summary?days=7", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 4
    assert body["decisions"] == {"approve": 2, "review": 1, "block": 1}
    assert body["review_rate"] == 0.25 and body["no_history_share"] == 0.25
    assert sum(b["count"] for b in body["score_histogram"]) == 4
    assert len(body["score_histogram"]) == 20
    assert body["daily"][0]["count"] == 4
    assert body["labels"] == {
        "labelled": 2,
        "confirmed_fraud": 1,
        "flagged_labelled": 2,
        "flagged_precision": 0.5,
    }
    assert body["latency_ms"]["target_p95"] == 100.0
    assert body["drift"] is None


@pytest.mark.parametrize("days", [0, 91])
def test_monitoring_days_validation(client, days) -> None:
    assert client.get(f"/v1/monitoring/summary?days={days}", headers=HEADERS).status_code == 422


def test_summarize_maths() -> None:
    now = datetime.now(UTC)
    df = pd.DataFrame(
        {
            "created_at": [now - timedelta(days=1)] * 2 + [now] * 3,
            "decision": ["approve", "review", "approve", "approve", "block"],
            "score": [0.01, 0.5, 0.049, 0.05, 1.0],
            "latency_ms": [10.0, 20.0, 30.0, 40.0, 1000.0],
            "history_available": [True, True, True, False, True],
            "is_fraud": [None, None, None, None, True],
        }
    )
    out = summarize(df, now - timedelta(days=2), now)
    assert out["total"] == 5 and out["block_rate"] == 0.2
    assert [d["count"] for d in out["daily"]] == [2, 3]
    hist = {b["bin_start"]: b["count"] for b in out["score_histogram"]}
    assert hist[0.0] == 2 and hist[0.05] == 1 and hist[0.95] == 1  # 1.0 is in the last bin
    assert out["latency_ms"]["p50"] == 30.0
    assert out["labels"]["flagged_precision"] == 1.0


def test_summarize_empty_window() -> None:
    now = datetime.now(UTC)
    empty = pd.DataFrame(
        columns=["created_at", "decision", "score", "latency_ms", "history_available", "is_fraud"]
    )
    out = summarize(empty, now - timedelta(days=7), now)
    assert out["total"] == 0 and out["review_rate"] is None and out["daily"] == []
    assert out["latency_ms"]["p95"] is None and out["labels"]["flagged_precision"] is None
