"""Step 4.5: store predictions off the hot path, and never let storage break scoring.

FastAPI runs background tasks after the response has been sent, so the client never
waits for the INSERT. If the database is down, the records are appended to a local
JSON-lines file instead (NFR-3: the API keeps scoring when the database is unavailable)
and can be replayed later.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy.orm import Session, sessionmaker

from fraud.api.breaker import CircuitBreaker
from fraud.api.metrics import PERSIST_FAILURES
from fraud.db.models import Prediction, Transaction
from fraud.db.repository import save_scored

logger = logging.getLogger("fraud.api.persistence")
_file_lock = threading.Lock()  # background tasks run on several threads


def _as_dict(obj) -> dict:
    return {c.key: getattr(obj, c.key) for c in obj.__table__.columns}


def persist_scored(
    factory: sessionmaker[Session],
    records: Sequence[tuple[Transaction, Prediction]],
    fallback_path: Path,
    breaker: CircuitBreaker | None = None,
) -> None:
    try:
        if breaker is not None and not breaker.allow():
            raise ConnectionError("database circuit open (recent failure)")
        with factory() as session:
            save_scored(session, records)
        if breaker is not None:
            breaker.success()
    except Exception as exc:
        if breaker is not None and not isinstance(exc, ConnectionError):
            breaker.failure()
        PERSIST_FAILURES.inc(len(records))
        logger.error(
            "persist_failed_using_fallback",
            extra={
                "error_type": type(exc).__name__,
                "count": len(records),
                "fallback_path": str(fallback_path),
            },
        )
        try:
            fallback_path.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                json.dumps({"transaction": _as_dict(t), "prediction": _as_dict(p)}, default=str)
                for t, p in records
            ]
            with _file_lock, fallback_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        except Exception:
            logger.exception("fallback_write_failed")
