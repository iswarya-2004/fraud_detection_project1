"""Send DEMO traffic to a running API so the dashboard has something to show.

    python scripts/simulate_traffic.py --n 400 --fraud-share 0.10 --label-share 0.5

- Replays real test-split transactions, moved 92 whole days later (into 2021, after the
  seeded history; whole days keep the time of day the model relies on).
- Frauds are OVERSAMPLED (real rate 0.33%) so the review queue is not empty: these
  numbers describe the demo, not the model's real-world behaviour.
- A share of the flagged predictions then gets its true label as a "chargeback", the way
  delayed labels arrive in production. The rest stay in the review queue.
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter

import httpx
import pandas as pd

from fraud.features.make_dataset import PROCESSED_DIR
from fraud.settings import get_settings

SHIFT = pd.Timedelta(days=92)


def sample(n: int, fraud_share: float, seed: int) -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    n_fraud = round(n * fraud_share)
    frauds = df[df["is_fraud"] == 1].sample(n_fraud, random_state=seed)
    legit = df[df["is_fraud"] == 0].sample(n - n_fraud, random_state=seed)
    return pd.concat([frauds, legit]).sort_values("trans_date_trans_time")


def to_request(r: pd.Series) -> dict:
    return {
        "cc_num": str(r["cc_num"]),
        "trans_time": (r["trans_date_trans_time"] + SHIFT).isoformat(),
        "amount": float(r["amt"]),
        "merchant": r["merchant"],
        "category": r["category"],
        "lat": float(r["lat"]),
        "long": float(r["long"]),
        "merch_lat": float(r["merch_lat"]),
        "merch_long": float(r["merch_long"]),
        "dob": r["dob"].date().isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Send demo traffic to the API")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--fraud-share", type=float, default=0.10)
    parser.add_argument("--label-share", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    key = os.environ.get("API_KEY") or get_settings().api_key_list[0]
    rng = random.Random(args.seed)
    decisions: Counter = Counter()
    outcome: Counter = Counter()  # (decision, truly fraud)
    flagged: list[tuple[str, bool]] = []

    with httpx.Client(base_url=args.url, headers={"X-API-Key": key}, timeout=30) as client:
        for _, row in sample(args.n, args.fraud_share, args.seed).iterrows():
            r = client.post("/v1/predict", json=to_request(row))
            r.raise_for_status()
            p = r.json()
            truth = bool(row["is_fraud"])
            decisions[p["decision"]] += 1
            outcome[(p["decision"], truth)] += 1
            if p["decision"] != "approve":
                flagged.append((p["prediction_id"], truth))

        labelled = [f for f in flagged if rng.random() < args.label_share]
        for pid, truth in labelled:
            client.post(
                f"/v1/feedback/{pid}", json={"is_fraud": truth, "source": "chargeback"}
            ).raise_for_status()

    print(f"Sent {args.n} demo transactions ({args.fraud_share:.0%} fraud, oversampled)")
    print(f"  decisions: {dict(decisions)}")
    for d in ("approve", "review", "block"):
        print(f"  {d:8s} fraud {outcome[(d, True)]:4d} | legit {outcome[(d, False)]:4d}")
    print(
        f"  labelled {len(labelled)} of {len(flagged)} flagged as chargebacks; "
        f"{len(flagged) - len(labelled)} left in the review/block queues"
    )


if __name__ == "__main__":
    main()
