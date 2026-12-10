"""Phase 10 game day: load the DB-down fallback file back into the database.

    python -m fraud.db.replay_fallback logs/predictions_fallback.jsonl
    docker compose exec api python -m fraud.db.replay_fallback /app/logs/predictions_fallback.jsonl

While PostgreSQL is down the API keeps scoring and appends every transaction and
prediction to a JSON-lines file (fraud.api.persistence). Once the database is back, this
puts them where they belong, so card history, monitoring and labels are complete again.

Safe to run more than once: rows whose transaction id is already stored are skipped
(e.g. a replay that died half-way). The file is never deleted: after a complete replay
it is renamed to `<name>.replayed-<UTC time>`, so the API starts a fresh one.
"""

from __future__ import annotations

import argparse
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import DateTime, Uuid, select
from sqlalchemy.orm import Session

from fraud.db.models import Prediction, Transaction
from fraud.db.repository import save_scored

CHUNK = 500


def _from_json(model, data: dict):
    """Undo json.dumps(default=str): UUID and datetime columns come back as text."""
    values = {}
    for column in model.__table__.columns:
        value = data.get(column.key)
        if value is None:
            continue  # e.g. created_at: never set before the insert; the DB fills it
        if isinstance(column.type, Uuid) and isinstance(value, str):
            value = uuid.UUID(value)
        elif isinstance(column.type, DateTime) and isinstance(value, str):
            value = datetime.fromisoformat(value)
        values[column.key] = value
    return model(**values)


def read_fallback(path: Path) -> tuple[list[tuple[Transaction, Prediction]], int]:
    """Records from the file, and the number of unreadable lines (e.g. a torn last line)."""
    records, bad = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            records.append(
                (
                    _from_json(Transaction, row["transaction"]),
                    _from_json(Prediction, row["prediction"]),
                )
            )
        except (ValueError, KeyError, TypeError):
            bad += 1
    return records, bad


def replay(session: Session, records: list[tuple[Transaction, Prediction]]) -> dict[str, int]:
    inserted = skipped = 0
    for i in range(0, len(records), CHUNK):
        chunk = records[i : i + CHUNK]
        ids = [t.id for t, _ in chunk]
        stored = set(session.scalars(select(Transaction.id).where(Transaction.id.in_(ids))))
        new = [(t, p) for t, p in chunk if t.id not in stored]
        if new:
            save_scored(session, new)
        inserted += len(new)
        skipped += len(chunk) - len(new)
    return {"inserted": inserted, "already_stored": skipped}


def main(argv: list[str] | None = None) -> int:
    from fraud.db.session import make_engine, make_session_factory
    from fraud.settings import DatabaseSettings

    parser = argparse.ArgumentParser(description="Replay the DB-down fallback file")
    parser.add_argument("path", type=Path)
    parser.add_argument("--keep", action="store_true", help="do not rename the file")
    args = parser.parse_args(argv)
    if not args.path.exists() or args.path.stat().st_size == 0:
        print(f"{args.path}: nothing to replay")
        return 0

    records, bad = read_fallback(args.path)
    engine = make_engine(DatabaseSettings().database_url, 60_000)
    try:
        with make_session_factory(engine)() as session:
            result = replay(session, records)
    finally:
        engine.dispose()
    print({"lines_read": len(records), "unreadable_lines": bad, **result})
    if bad:
        print("Unreadable lines found: file kept as it is, inspect it before deleting anything")
        return 1
    if not args.keep:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        done = args.path.with_name(f"{args.path.name}.replayed-{stamp}")
        args.path.rename(done)
        print(f"Renamed to {done}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
