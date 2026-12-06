"""Shared helpers for tests that run the API (fixtures using them live in conftest.py)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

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


def db_session(settings: Settings) -> Session:
    return Session(create_engine(settings.database_url))
