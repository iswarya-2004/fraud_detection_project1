"""Database circuit breaker (Phase 10 game day, scenario 5)."""

from __future__ import annotations

import json

import psycopg.errors
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from api_support import HEADERS, make_settings, payload
from fraud.api.breaker import CircuitBreaker
from fraud.api.main import create_app
from fraud.api.routers import predict


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_opens_on_failure_and_retries_after_cooldown() -> None:
    clock = Clock()
    b = CircuitBreaker(cooldown_s=5, clock=clock)
    assert b.allow()
    b.failure()
    assert not b.allow()
    clock.now += 4.9
    assert not b.allow()
    clock.now += 0.2
    assert b.allow()  # half-open: one try
    b.failure()
    assert not b.allow()  # failed again: another cooldown
    clock.now += 5
    b.success()
    assert b.allow()


def test_database_outage_costs_one_attempt_not_every_request(tmp_path, bundle, monkeypatch):
    calls = []

    def unreachable(*args, **kwargs):
        calls.append(1)
        raise OperationalError("SELECT", {}, Exception("connection refused"))

    monkeypatch.setattr(predict, "card_history", unreachable)
    s = make_settings(tmp_path, database_url="sqlite:///" + (tmp_path / "x" / "db").as_posix())
    with TestClient(create_app(s, model_loader=lambda _: bundle)) as c:
        bodies = [c.post("/v1/predict", json=payload(), headers=HEADERS).json() for _ in range(5)]
    assert all(b["history_available"] is False for b in bodies)
    assert len(calls) == 1  # the 4 later requests skipped the database
    lines = s.fallback_log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5  # every prediction still kept (fallback file)
    assert {json.loads(x)["prediction"]["id"] for x in lines} == {
        b["prediction_id"] for b in bodies
    }


@pytest.mark.parametrize(
    ("orig", "opens"),
    [
        (psycopg.errors.QueryCanceled("canceling statement due to statement timeout"), False),
        (psycopg.OperationalError("connection refused"), True),
    ],
)
def test_only_unreachable_database_opens_the_breaker(orig, opens) -> None:
    exc = OperationalError("SELECT", {}, orig)
    assert predict._is_connection_error(exc) is opens


def test_model_load_is_retried_until_the_registry_is_back(settings, bundle) -> None:
    import asyncio
    from types import SimpleNamespace

    from fraud.api.main import _retry_model_load

    attempts = []

    def loader(_settings):
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("registry down")
        return bundle

    app = SimpleNamespace(state=SimpleNamespace(bundle=None, shadow_bundle=None))
    asyncio.run(_retry_model_load(app, settings, loader, every_s=0.01))
    assert app.state.bundle is bundle and len(attempts) == 3


def test_api_starts_without_model_and_is_not_ready(settings, bundle) -> None:
    def down(_settings):
        raise ConnectionError("registry down")

    with TestClient(create_app(settings, model_loader=down)) as c:
        assert c.get("/health/live").status_code == 200
        assert c.get("/health/ready").status_code == 503
        assert c.post("/v1/predict", json=payload(), headers=HEADERS).status_code == 503
