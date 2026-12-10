"""Step 10.2: promote a challenger or roll back, by moving registry aliases.

    python -m fraud.training.promote status   --tracking-uri http://127.0.0.1:5000
    python -m fraud.training.promote promote  --version 3 --reason "beat v1 on 2020-12 holdout"
    python -m fraud.training.promote rollback --reason "recall alert after promotion"

Nothing is deleted. A promotion only moves pointers:

    champion  -> the new version (what the API loads)
    previous  -> the old champion (one command away: `rollback`)
    challenger is removed from the promoted version

Every move is written into the version tags (who, when, why), so the registry itself is
the audit log. The API reads the alias at startup: after a move, restart it
(`docker compose restart api`, or redeploy) and check /v1/model or /metrics
`fraud_model_info`. A running API keeps its model until restarted (no silent swap).

Promotion refuses a version whose retraining gate failed (tag gate=fail) or was never
checked, unless --force is given; the reason is then stored with the version.
"""

from __future__ import annotations

import argparse
import getpass
import sys
from datetime import UTC, datetime

CHAMPION, PREVIOUS, CHALLENGER = "champion", "previous", "challenger"


def _alias_version(client, name: str, alias: str) -> str | None:
    try:
        # str(): MLflow's SQL store returns the version as int, its HTTP server as str
        return str(client.get_model_version_by_alias(name, alias).version)
    except Exception:  # noqa: BLE001  (MlflowException: alias not set)
        return None


def _stamp(client, name: str, version: str, event: str, reason: str) -> None:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(name, version, f"{event}_at", now)
    client.set_model_version_tag(name, version, f"{event}_by", getpass.getuser())
    client.set_model_version_tag(name, version, f"{event}_reason", reason)


def status(client, name: str) -> dict[str, str | None]:
    return {a: _alias_version(client, name, a) for a in (CHAMPION, PREVIOUS, CHALLENGER)}


def promote(client, name: str, version: str, reason: str, force: bool = False) -> dict:
    version = str(version)
    gate = client.get_model_version(name, version).tags.get("gate")
    if gate != "pass" and not force:
        raise SystemExit(
            f"v{version} has gate={gate!r}: refusing. Run fraud.training.retrain first, "
            "or use --force with a --reason (stored on the version)."
        )
    old = _alias_version(client, name, CHAMPION)
    if old == version:
        raise SystemExit(f"v{version} is already the champion")
    if old is not None:
        client.set_registered_model_alias(name, PREVIOUS, old)
        _stamp(client, name, old, "retired", reason)
    client.set_registered_model_alias(name, CHAMPION, version)
    if _alias_version(client, name, CHALLENGER) == version:
        client.delete_registered_model_alias(name, CHALLENGER)
    _stamp(client, name, version, "promoted", reason + (" [FORCED]" if force else ""))
    return {"champion": version, "previous": old}


def rollback(client, name: str, reason: str) -> dict:
    """Swap champion and previous. Running it twice undoes it."""
    current = _alias_version(client, name, CHAMPION)
    previous = _alias_version(client, name, PREVIOUS)
    if previous is None:
        raise SystemExit("No 'previous' alias: nothing to roll back to")
    client.set_registered_model_alias(name, CHAMPION, previous)
    if current is not None:
        client.set_registered_model_alias(name, PREVIOUS, current)
        _stamp(client, name, current, "rolled_back", reason)
    _stamp(client, name, previous, "restored", reason)
    return {"champion": previous, "previous": current}


def main(argv: list[str] | None = None) -> int:
    from mlflow import MlflowClient, set_tracking_uri

    from fraud.settings import DEFAULT_TRACKING_URI, MODEL_NAME

    parser = argparse.ArgumentParser(description="Move the champion alias")
    parser.add_argument("action", choices=["status", "promote", "rollback"])
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--version", help="model version to promote")
    parser.add_argument("--reason", default="", help="why (stored on the version)")
    parser.add_argument("--force", action="store_true", help="promote despite the gate")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(errors="replace")  # Windows console (cp1252) vs MLflow's emoji

    set_tracking_uri(args.tracking_uri)
    client = MlflowClient()
    if args.action == "status":
        result = status(client, MODEL_NAME)
    else:
        if not args.reason:
            parser.error(f"{args.action} needs --reason")
        if args.action == "promote":
            if not args.version:
                parser.error("promote needs --version")
            result = promote(client, MODEL_NAME, args.version, args.reason, args.force)
        else:
            result = rollback(client, MODEL_NAME, args.reason)
        print("Restart the API to load it: docker compose restart api")
        # The drift reference holds the serving model's scores and threshold (Phase 9):
        # after a change of champion, the drift job would compare against the wrong model.
        print(
            "Then rebuild the drift reference for the new champion:\n"
            f"  python -m fraud.monitoring.reference --tracking-uri {args.tracking_uri}"
        )
    print({k: (f"v{v}" if v else None) for k, v in result.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
