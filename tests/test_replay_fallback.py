"""Game-day tool: replay the DB-down fallback file (Phase 10)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from api_support import HEADERS, db_session, payload
from fraud.api.main import create_app
from fraud.db import replay_fallback as rf
from fraud.db.models import Prediction, Transaction


def _fill_fallback(settings, bundle, n: int) -> None:
    """Score `n` requests while the database 'is down' (wrong URL)."""
    down = settings.model_copy(update={"database_url": "postgresql+psycopg://x:y@127.0.0.1:1/none"})
    with TestClient(create_app(down, model_loader=lambda _: bundle)) as c:
        for i in range(n):
            body = payload(trans_time=f"2019-03-01T2{i}:00:00")
            assert c.post("/v1/predict", json=body, headers=HEADERS).status_code == 200


def _count(settings, model) -> int:
    with db_session(settings) as s:
        return s.scalar(select(func.count()).select_from(model))


def test_replay_restores_rows_once_and_renames_the_file(settings, bundle, monkeypatch) -> None:
    _fill_fallback(settings, bundle, 3)
    path = settings.fallback_log_path
    assert len(path.read_text().splitlines()) == 3

    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    assert rf.main([str(path), "--keep"]) == 0
    assert _count(settings, Transaction) == 3 and _count(settings, Prediction) == 3
    with db_session(settings) as s:
        p = s.execute(select(Prediction)).scalars().first()
        assert p.top_features and p.features and p.created_at is not None

    assert rf.main([str(path)]) == 0  # second run: nothing duplicated
    assert _count(settings, Prediction) == 3
    assert not path.exists()
    assert len(list(path.parent.glob(path.name + ".replayed-*"))) == 1


def test_torn_line_is_reported_and_file_kept(settings, bundle, monkeypatch) -> None:
    _fill_fallback(settings, bundle, 2)
    path = settings.fallback_log_path
    with path.open("a") as fh:
        fh.write('{"transaction": {"id": "abc')  # process killed mid-write
    monkeypatch.setenv("DATABASE_URL", settings.database_url)
    assert rf.main([str(path)]) == 1
    assert path.exists() and _count(settings, Prediction) == 2


def test_missing_file_is_fine(tmp_path) -> None:
    assert rf.main([str(tmp_path / "none.jsonl")]) == 0
