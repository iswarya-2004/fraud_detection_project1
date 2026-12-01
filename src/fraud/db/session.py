"""Database engine and sessions.

Every query on the request path gets a server-side statement timeout, so a slow database
makes the API degrade (score without history) instead of hang.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker


def make_engine(url: str, statement_timeout_ms: int = 200) -> Engine:
    if url.startswith("postgresql"):
        connect_args = {
            "connect_timeout": 2,  # seconds
            "options": f"-c statement_timeout={statement_timeout_ms}",
        }
    elif url.startswith("sqlite"):
        # Background tasks run on other threads; SQLite is only used in unit tests.
        connect_args = {"check_same_thread": False}
    else:
        connect_args = {}
    # pool_pre_ping replaces dead connections (e.g. after a database restart).
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    if url.startswith("sqlite"):
        # SQLite ignores foreign keys unless asked; enforce them so tests behave like
        # Postgres (a real bug, prediction inserted before its transaction, once
        # passed on SQLite and failed on Postgres).
        @event.listens_for(engine, "connect")
        def _enforce_foreign_keys(dbapi_connection, _record) -> None:
            dbapi_connection.execute("PRAGMA foreign_keys=ON")

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def ping(factory: sessionmaker[Session]) -> bool:
    """True if the database answers a trivial query."""
    try:
        with factory() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False
