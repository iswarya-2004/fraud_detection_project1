"""Integration tests against a REAL PostgreSQL (skipped unless TEST_DATABASE_URL is set).

    docker compose up -d db
    docker compose exec db psql -U fraud -d fraud -c "CREATE DATABASE fraud_test"
    $env:TEST_DATABASE_URL = "postgresql+psycopg://fraud:<password>@127.0.0.1:5433/fraud_test"
    pytest -m postgres

Uses a separate database: the tests create and drop every table via Alembic.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

from fraud.api.main import create_app
from fraud.data.load import PROJECT_ROOT
from fraud.db.models import Feedback, Prediction, Transaction
from fraud.db.repository import card_history
from fraud.serving.features import hash_card
from fraud.serving.model import make_bundle
from fraud.settings import Settings

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set"),
]
KEY = {"X-API-Key": "pg-key"}


def alembic_config() -> Config:
    cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", URL)
    cfg.attributes["configure_logger"] = False
    return cfg


@pytest.fixture(scope="module")
def migrated():
    cfg = alembic_config()
    command.downgrade(cfg, "base")  # start clean even if an earlier run was interrupted
    command.upgrade(cfg, "head")
    yield
    command.downgrade(cfg, "base")


@pytest.fixture
def client(migrated, fitted_tree_pipeline, tmp_path):
    engine = create_engine(URL)
    with engine.begin() as conn:  # each test starts with empty tables
        for table in ("feedback", "predictions", "transactions"):
            conn.exec_driver_sql(f"DELETE FROM {table}")
    settings = Settings(
        _env_file=None,
        database_url=URL,
        api_keys="pg-key",
        card_hash_salt="pg-salt",
        fallback_log_path=tmp_path / "fallback.jsonl",
        log_level="WARNING",
    )
    bundle = make_bundle(fitted_tree_pipeline, "fraud-detector", "3", 0.4, 0.9)
    with TestClient(create_app(settings, model_loader=lambda _: bundle)) as c:
        yield c


def body(**overrides) -> dict:
    b = {
        "cc_num": "4532015112830366",
        "trans_time": "2020-06-01T02:15:00",
        "amount": 640.0,
        "merchant": "Shop",
        "category": "shopping_net",
        "lat": 40.0,
        "long": -75.0,
        "merch_lat": 40.3,
        "merch_long": -75.2,
        "dob": "1970-01-01",
    }
    b.update(overrides)
    return b


def test_migrations_create_the_expected_schema(migrated) -> None:
    insp = inspect(create_engine(URL))
    assert {"transactions", "predictions", "feedback"} <= set(insp.get_table_names())
    indexes = {i["name"] for i in insp.get_indexes("transactions")}
    assert "ix_transactions_card_time_amount" in indexes


def test_predict_writes_rows_to_postgres_and_feedback_joins(client) -> None:
    r = client.post("/v1/predict", json=body(), headers=KEY)
    assert r.status_code == 200
    pid = uuid.UUID(r.json()["prediction_id"])

    with Session(create_engine(URL)) as s:
        pred = s.get(Prediction, pid)
        txn = s.get(Transaction, pred.transaction_id)
        assert pred.score == pytest.approx(r.json()["score"], abs=1e-6)
        assert txn.cc_num_hash == hash_card("4532015112830366", "pg-salt")
        assert isinstance(pred.top_features, list) and len(pred.top_features) == 5  # JSONB

    fb = client.post(f"/v1/feedback/{pid}", json={"is_fraud": True}, headers=KEY)
    assert fb.status_code == 201
    assert (
        client.post(f"/v1/feedback/{pid}", json={"is_fraud": True}, headers=KEY).status_code == 409
    )
    with Session(create_engine(URL)) as s:
        label = s.scalars(select(Feedback).where(Feedback.prediction_id == pid)).one()
        assert label.is_fraud is True and label.source == "analyst"


def test_velocity_query_on_postgres(client) -> None:
    for t, amt in [("2020-06-01T01:00:00", 10.0), ("2020-06-01T02:00:00", 30.0)]:
        client.post("/v1/predict", json=body(trans_time=t, amount=amt), headers=KEY)
    card = hash_card("4532015112830366", "pg-salt")
    with Session(create_engine(URL)) as s:
        recent, prior = card_history(
            s, [card], since=datetime(2020, 6, 1, 1, 30), until=datetime(2020, 6, 1, 3)
        )
    assert recent["amount"].tolist() == [30.0]
    assert prior.loc[card, "prior_count"] == 1 and prior.loc[card, "prior_sum"] == 10.0


def test_score_constraint_is_enforced_by_the_database(migrated) -> None:
    from sqlalchemy.exc import IntegrityError

    with Session(create_engine(URL)) as s:
        txn = Transaction(
            cc_num_hash="x",
            trans_time=datetime(2020, 1, 1),
            amount=1.0,
            merchant="m",
            category="home",
        )
        s.add(txn)
        s.flush()
        s.add(
            Prediction(
                transaction_id=txn.id,
                model_name="m",
                model_version="1",
                score=1.5,  # impossible score: the CHECK constraint must reject it
                threshold=0.4,
                decision="approve",
                history_available=True,
            )
        )
        with pytest.raises(IntegrityError):
            s.commit()


def test_report_reads_get_a_longer_timeout_than_scoring(migrated) -> None:
    """Phase 11 bug: the review queue was cancelled by the 200 ms scoring timeout."""
    from sqlalchemy.exc import OperationalError

    from fraud.api.routers.reports import report_session
    from fraud.db.session import make_engine, make_session_factory

    factory = make_session_factory(make_engine(URL, statement_timeout_ms=200))
    with pytest.raises(OperationalError, match="statement timeout"), factory() as s:  # scoring
        s.execute(text("SELECT pg_sleep(0.3)"))
    with report_session(factory, 2000) as s:  # report path: the same query succeeds
        s.execute(text("SELECT pg_sleep(0.3)"))
    with factory() as s:  # SET LOCAL ended with its transaction: back to the short limit
        assert s.execute(text("SHOW statement_timeout")).scalar() == "200ms"
