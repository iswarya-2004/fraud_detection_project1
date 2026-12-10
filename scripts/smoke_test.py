"""Step 6.3: end-to-end smoke test against a RUNNING stack (docker compose up).

    python scripts/smoke_test.py                  # uses API_URL / API key from .env
    python scripts/smoke_test.py --no-docker      # skip the in-container dashboard check
    python scripts/smoke_test.py --prometheus-url http://127.0.0.1:9090   # + Phase 9 check

The guide's flow: stack up -> dashboard loads -> predict -> feedback -> DB row has a label.
Each step prints PASS/FAIL; the exit code is non-zero if any step fails, so the same
script can gate a deployment in CI/CD (Phase 7).

It uses a fresh random card number every run, so repeated runs never share history.
"""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import time
from datetime import datetime

import httpx
from dotenv import load_dotenv

RESULTS: list[tuple[str, bool, str]] = []


def step(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    return ok


def wait_for(api: httpx.Client, path: str, timeout_s: float) -> dict | None:
    """Poll until `path` answers 200: right after `up`/`restart` the server needs a few
    seconds before it accepts connections, and longer before the model is loaded."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            r = api.get(path)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(2)
    return None


def transaction() -> dict:
    card = "4" + "".join(random.choices("0123456789", k=15))
    return {
        "cc_num": card,
        "trans_time": datetime.now().replace(microsecond=0).isoformat(),
        "amount": 42.17,
        "merchant": "Smoke Test Grocery",
        "category": "grocery_pos",
        "lat": 40.7,
        "long": -74.0,
        "merch_lat": 40.72,
        "merch_long": -74.01,
        "dob": "1985-06-15",
    }


def feedback_when_stored(api: httpx.Client, pid: str, timeout_s: float = 10) -> httpx.Response:
    """The prediction is saved by a background task AFTER the response is sent, so the
    first feedback can arrive before the row exists (404). Retry briefly."""
    deadline = time.monotonic() + timeout_s
    while True:
        r = api.post(f"/v1/feedback/{pid}", json={"is_fraud": False, "source": "analyst"})
        if r.status_code != 404 or time.monotonic() > deadline:
            return r
        time.sleep(0.5)


def predictions_counted(metrics_text: str) -> float:
    """Sum of fraud_predictions_total over all labels, from a /metrics page."""
    return sum(
        float(line.rsplit(" ", 1)[1])
        for line in metrics_text.splitlines()
        if line.startswith("fraud_predictions_total{")
    )


def prometheus_value(prom: httpx.Client, query: str, timeout_s: float) -> float | None:
    """Poll a PromQL query until it returns a value (scrapes happen every 15 s)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            result = prom.get("/api/v1/query", params={"query": query}).json()["data"]["result"]
            if result:
                return float(result[0]["value"][1])
        except (httpx.HTTPError, KeyError, ValueError):
            pass
        time.sleep(3)
    return None


def run(args: argparse.Namespace) -> None:
    api = httpx.Client(base_url=args.api_url, headers={"X-API-Key": args.api_key}, timeout=10)

    # 1. API up and ready (model loaded from the registry + DB reachable)
    started = time.monotonic()
    if not step("api live", wait_for(api, "/health/live", args.wait) is not None):
        return
    ready = wait_for(api, "/health/ready", args.wait)
    print(f"       ready after {time.monotonic() - started:.0f} s")
    if not step("api ready", ready is not None, str(ready["checks"]) if ready else "timed out"):
        return

    # 2. dashboard: the Streamlit server is up ...
    try:
        r = httpx.get(f"{args.dashboard_url}/_stcore/health", timeout=10)
        step("dashboard health", r.status_code == 200, r.text.strip())
    except httpx.HTTPError as exc:
        step("dashboard health", False, str(exc))
    # ... and, from INSIDE its container, can reach the API with its own key
    if not args.no_docker:
        selfcheck = ["python", "-m", "fraud.dashboard.selfcheck"]
        p = subprocess.run(
            ["docker", "compose", "exec", "-T", "dashboard", *selfcheck],
            capture_output=True,
            text=True,
        )
        step("dashboard -> api", p.returncode == 0, (p.stdout or p.stderr).strip())

    # 3. predict
    r = api.post("/v1/predict", json=transaction())
    if not step("predict", r.status_code == 200, f"HTTP {r.status_code}"):
        return
    pred = r.json()
    pid = pred["prediction_id"]
    print(
        f"       score={pred['score']:.4f} decision={pred['decision']} "
        f"model v{pred['model_version']} latency={pred['latency_ms']:.0f} ms"
    )

    # 4. feedback
    r = feedback_when_stored(api, pid)
    step("feedback", r.status_code == 201, f"HTTP {r.status_code}")

    # 5. the stored row now carries the label
    #    a) a second label is refused: the DB has a feedback row for this prediction
    r = api.post(f"/v1/feedback/{pid}", json={"is_fraud": True, "source": "analyst"})
    step("duplicate label refused", r.status_code == 409, f"HTTP {r.status_code}")
    #    b) the label is visible where the dashboard reads it
    r = api.get("/v1/predictions", params={"decision": pred["decision"], "limit": 500})
    row = next((p for p in r.json()["predictions"] if p["prediction_id"] == pid), None)
    step(
        "label visible via /v1/predictions",
        row is not None and row["label"] is False,
        "label=False" if row else "row not in the top 500 by score for this decision",
    )

    # 6. Phase 9: /metrics counts predictions (with several workers: summed over all)
    counted = predictions_counted(api.get("/metrics").text)
    step("metrics count predictions", counted >= 1, f"fraud_predictions_total = {counted:.0f}")
    #    ... and Prometheus really scrapes them (only when its URL is given)
    if args.prometheus_url:
        with httpx.Client(base_url=args.prometheus_url, timeout=5) as prom:
            value = prometheus_value(prom, "sum(fraud_predictions_total) >= 1", 60)
        step(
            "prometheus scrapes api",
            value is not None,
            f"sum(fraud_predictions_total) = {value:.0f}" if value else "no data after 60 s",
        )


def main() -> int:
    load_dotenv()
    keys = [k.strip() for k in os.environ.get("API_KEYS", "").split(",") if k.strip()]
    parser = argparse.ArgumentParser(description="End-to-end smoke test of the running stack")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8501")
    parser.add_argument("--api-key", default=keys[0] if keys else "")
    parser.add_argument("--wait", type=float, default=60, help="seconds to wait for readiness")
    parser.add_argument("--no-docker", action="store_true")
    parser.add_argument("--prometheus-url", default="", help="also check Prometheus scraping")
    args = parser.parse_args()

    run(args)
    failed = [name for name, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    return 1 if failed or not RESULTS else 0


if __name__ == "__main__":
    sys.exit(main())
