"""Measure single-prediction latency of a running API (NFR-1: p95 < 100 ms).

    uvicorn fraud.api.main:create_app --factory --port 8000      # in another terminal
    python scripts/latency_check.py --n 300

Sends real cards from the test split, moved to January 2021 (after the seeded history),
one request at a time. Reports two numbers:
- server: the `latency_ms` the API measured (features + model + SHAP + DB history query)
- client: the full round trip on this machine (adds HTTP, validation, JSON)

Every request is stored like a real one, so it becomes part of that card's history.
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import time

import httpx
import numpy as np
import pandas as pd

from fraud.features.make_dataset import PROCESSED_DIR
from fraud.settings import get_settings


def build_requests(n: int, seed: int = 0) -> list[dict]:
    df = pd.read_parquet(PROCESSED_DIR / "test.parquet").sample(n, random_state=seed)
    rng = random.Random(seed)
    out = []
    for i, (_, r) in enumerate(df.iterrows()):
        when = pd.Timestamp("2021-01-01") + pd.Timedelta(minutes=10 * i + rng.randint(0, 9))
        out.append(
            {
                "cc_num": str(r["cc_num"]),
                "trans_time": when.isoformat(),
                "amount": float(r["amt"]),
                "merchant": r["merchant"],
                "category": r["category"],
                "lat": float(r["lat"]),
                "long": float(r["long"]),
                "merch_lat": float(r["merch_lat"]),
                "merch_long": float(r["merch_long"]),
                "dob": r["dob"].date().isoformat(),
            }
        )
    return out


def pct(values: list[float]) -> str:
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return f"p50 {p50:6.1f} ms | p95 {p95:6.1f} ms | p99 {p99:6.1f} ms"


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-prediction latency check")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    key = os.environ.get("API_KEY") or get_settings().api_key_list[0]
    requests = build_requests(args.n + args.warmup)
    client_ms, server_ms, decisions, no_history = [], [], {}, 0
    with httpx.Client(base_url=args.url, headers={"X-API-Key": key}, timeout=10) as client:
        for i, body in enumerate(requests):
            start = time.perf_counter()
            r = client.post("/v1/predict", json=body)
            elapsed = (time.perf_counter() - start) * 1000
            r.raise_for_status()
            if i < args.warmup:
                continue
            data = r.json()
            client_ms.append(elapsed)
            server_ms.append(data["latency_ms"])
            decisions[data["decision"]] = decisions.get(data["decision"], 0) + 1
            no_history += not data["history_available"]

    print(f"{args.n} sequential requests (after {args.warmup} warm-up)")
    print(f"  server: {pct(server_ms)}")
    print(f"  client: {pct(client_ms)}")
    print(f"  mean client {statistics.mean(client_ms):.1f} ms | decisions {decisions}")
    print(f"  scored without history: {no_history}")


if __name__ == "__main__":
    main()
