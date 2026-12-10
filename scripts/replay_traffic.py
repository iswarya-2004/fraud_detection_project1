"""Phase 9 rehearsal: replay a contiguous stretch of REAL test-period traffic through the API.

    python scripts/replay_traffic.py --start 2020-10-05 --days 14
    python scripts/replay_traffic.py --start 2020-10-19 --days 7 --amount-scale 1.5

Unlike simulate_traffic.py (a small demo sample with frauds oversampled), this sends
EVERY transaction of the period, at the real fraud rate, in time order, so the weekly
monitoring jobs see realistic windows:

- Times move 13 weeks later (into 2021, after the seeded card history). Whole weeks keep
  the weekday and the time of day; the cards' stored history continues naturally.
- Labels arrive the way production gets them (labelling is instant here; the jobs'
  --now / --label-delay-days simulate the waiting):
    * analysts label a share of the flagged transactions (default 90%) with the truth;
    * every fraud that was APPROVED comes back as a chargeback.
- `--amount-scale` multiplies amounts: a deliberate drift for the rehearsal.

Writes the ground truth per week (from the API's own decisions + the true labels) to a
JSON file, so the job's report can be checked against it.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import httpx
import pandas as pd

from fraud.data.validate import LABEL_COL, TIME_COL
from fraud.features.make_dataset import PROCESSED_DIR
from fraud.settings import get_settings

SHIFT = pd.Timedelta(weeks=13)


def to_request(r: pd.Series, amount_scale: float) -> dict:
    return {
        "cc_num": str(r["cc_num"]),
        "trans_time": (r[TIME_COL] + SHIFT).isoformat(),
        "amount": round(float(r["amt"]) * amount_scale, 2),
        "merchant": r["merchant"],
        "category": r["category"],
        "lat": float(r["lat"]),
        "long": float(r["long"]),
        "merch_lat": float(r["merch_lat"]),
        "merch_long": float(r["merch_long"]),
        "dob": r["dob"].date().isoformat(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay real test-period traffic")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--start", required=True, help="first day (test period), e.g. 2020-10-05")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--amount-scale", type=float, default=1.0)
    parser.add_argument("--analyst-share", type=float, default=0.9)
    # Small batches on purpose: the card-history query costs ~1.4 ms per card and the API
    # allows 200 ms, so a batch of 500 cards is scored WITHOUT history (found in the
    # Phase 9 rehearsal, docs/monitoring.md section 7).
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--pause", type=float, default=0.3, help="seconds between batches")
    parser.add_argument("--truth", type=Path, default=Path("replay_truth.json"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    df = pd.read_parquet(PROCESSED_DIR / "test.parquet")
    t = pd.to_datetime(df[TIME_COL])
    start = pd.Timestamp(args.start)
    df = df[(t >= start) & (t < start + pd.Timedelta(days=args.days))].sort_values(TIME_COL)
    print(
        f"Replaying {len(df):,} transactions ({int(df[LABEL_COL].sum())} frauds), "
        f"{args.start} + {args.days} days -> +13 weeks, amount x{args.amount_scale}"
    )

    key = os.environ.get("API_KEY") or get_settings().api_key_list[0]
    rng = random.Random(args.seed)
    weeks: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    labels: list[tuple[str, bool, str]] = []
    started = time.monotonic()

    with httpx.Client(base_url=args.url, headers={"X-API-Key": key}, timeout=120) as client:
        rows = df.to_dict("records")
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            body = {"transactions": [to_request(pd.Series(r), args.amount_scale) for r in chunk]}
            r = client.post("/v1/predict/batch", json=body)
            r.raise_for_status()
            for row, p in zip(chunk, r.json()["predictions"], strict=True):
                truth = bool(row[LABEL_COL])
                flagged = p["decision"] != "approve"
                week = (row[TIME_COL] + SHIFT).to_period("W-SUN").start_time.date().isoformat()
                w = weeks[week]
                w["scored"] += 1
                w["flagged"] += flagged
                w["fraud"] += truth
                w["caught"] += flagged and truth
                if flagged and rng.random() < args.analyst_share:
                    labels.append((p["prediction_id"], truth, "analyst"))
                    w["flagged_labelled"] += 1
                    w["caught_labelled"] += truth
                elif not flagged and truth:
                    labels.append((p["prediction_id"], True, "chargeback"))
            time.sleep(args.pause)  # let the background task store this batch (card history)
        scored_s = time.monotonic() - started

        for pid, is_fraud, source in labels:
            for _ in range(20):  # the prediction may still be in the background insert
                r = client.post(
                    f"/v1/feedback/{pid}", json={"is_fraud": is_fraud, "source": source}
                )
                if r.status_code != 404:
                    break
                time.sleep(0.5)
            r.raise_for_status()

    truth = {}
    for week, w in sorted(weeks.items()):
        missed = w["fraud"] - w["caught"]
        truth[week] = {
            **w,
            "true_recall": round(w["caught"] / w["fraud"], 4) if w["fraud"] else None,
            # What the monitoring job can know: unlabelled flagged frauds are invisible.
            "expected_measured_recall": (
                round(w["caught_labelled"] / (w["caught_labelled"] + missed), 4)
                if w["caught_labelled"] + missed
                else None
            ),
            "expected_precision": (
                round(w["caught_labelled"] / w["flagged_labelled"], 4)
                if w["flagged_labelled"]
                else None
            ),
        }
    args.truth.write_text(json.dumps(truth, indent=2), encoding="utf-8")
    print(
        f"Scored in {scored_s:.0f} s ({len(df) / scored_s:,.0f} transactions/s); "
        f"posted {len(labels)} labels"
    )
    for week, w in truth.items():
        print(
            f"  week {week}: {w['scored']:,} scored, {w['flagged']} flagged, {w['fraud']} "
            f"frauds, true recall {w['true_recall']}, expected measured recall "
            f"{w['expected_measured_recall']}, expected precision {w['expected_precision']}"
        )


if __name__ == "__main__":
    main()
