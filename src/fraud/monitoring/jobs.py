"""Steps 9.2-9.3: the batch monitoring jobs. Each run stores one row in monitoring_reports.

    python -m fraud.monitoring.jobs drift            # last 7 days vs the reference
    python -m fraud.monitoring.jobs performance      # weekly precision / recall / PR-AUC
    python -m fraud.monitoring.jobs all              # both (what the weekly schedule runs)
    python -m fraud.monitoring.jobs shadow           # Phase 10: champion vs shadow model

In the containers (dev or server):

    docker compose run --rm api python -m fraud.monitoring.jobs all \
        --reference /app/reference/reference.parquet

The API turns the latest reports into Prometheus metrics (fraud.api.metrics) and the
dashboard shows them; Prometheus alerts when they cross a threshold or get stale.
Needs only DATABASE_URL (no API keys).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

from fraud.db.models import MonitoringReport
from fraud.db.repository import (
    drift_rows,
    flag_counts,
    performance_rows,
    save_report,
    shadow_rows,
)
from fraud.monitoring.drift import MIN_ROWS, drift_report
from fraud.monitoring.performance import LABEL_DELAY_DAYS, MIN_FRAUDS, weekly_performance
from fraud.monitoring.reference import DEFAULT_PATH, SCORE_COL, load_reference
from fraud.monitoring.shadow import shadow_report

JOB_STATEMENT_TIMEOUT_MS = 120_000  # batch queries; the API's own limit is 200 ms


def refresh_statistics(session: Session) -> None:
    """Update PostgreSQL's table statistics before the window queries.

    The jobs always ask about the NEWEST transactions, which are newer than anything in
    the statistics until autovacuum re-analyses the table (only after ~10% of a 1.9M-row
    table changed). Then the planner expects 1 row, picks a nested loop, and the drift
    query ran into the 120 s limit in the Phase 9 rehearsal. ANALYZE samples the tables
    in about a second.
    """
    if session.get_bind().dialect.name == "postgresql":
        session.execute(text("ANALYZE transactions, predictions, feedback"))
        session.commit()


def run_drift(
    session: Session,
    reference: pd.DataFrame,
    meta: dict,
    until: datetime,
    days: int = 7,
    min_rows: int = MIN_ROWS,
) -> MonitoringReport:
    since = until - timedelta(days=days)
    rows = drift_rows(session, since, until)
    features = pd.DataFrame(rows["features"].tolist(), columns=meta["features"])

    # Flag rate of the window before, for "flag rate doubled" (needs enough rows too).
    prev_total, prev_flagged = flag_counts(session, since - timedelta(days=days), since)
    previous = prev_flagged / prev_total if prev_total >= min_rows else None

    summary = drift_report(
        reference[meta["features"]],
        features,
        categorical=set(meta["categorical"]),
        reference_scores=reference[SCORE_COL],
        current_scores=rows["score"].astype(float),
        threshold=float(meta["threshold"]),
        previous_flag_rate=previous,
        min_rows=min_rows,
    )
    serving = sorted(rows["model_version"].astype(str).unique().tolist())
    summary["reference_model_version"] = meta["model_version"]
    summary["current_model_versions"] = serving
    # Scores of another model version are not comparable with this reference's scores.
    summary["version_mismatch"] = any(v != str(meta["model_version"]) for v in serving)
    report = MonitoringReport(
        kind="drift",
        window_start=since,
        window_end=until,
        model_version=",".join(serving) or None,
        status=summary["status"],
        summary=summary,
    )
    return save_report(session, report)


def run_performance(
    session: Session,
    now: datetime,
    weeks: int = 12,
    label_delay_days: int = LABEL_DELAY_DAYS,
    min_frauds: int = MIN_FRAUDS,
) -> MonitoringReport:
    since = pd.Timestamp(now - timedelta(weeks=weeks)).to_period("W-SUN").start_time
    df = performance_rows(session, since.to_pydatetime(), now)
    summary = weekly_performance(df, now, label_delay_days=label_delay_days, min_frauds=min_frauds)
    report = MonitoringReport(
        kind="performance",
        window_start=since.to_pydatetime(),
        window_end=now,
        model_version=None,
        status=summary["status"],
        summary=summary,
    )
    return save_report(session, report)


def run_shadow(
    session: Session,
    now: datetime,
    days: int = 60,
    label_delay_days: int = LABEL_DELAY_DAYS,
    min_frauds: int = MIN_FRAUDS,
) -> MonitoringReport:
    """Champion vs shadow over the last `days` (long enough to include mature weeks)."""
    since = now - timedelta(days=days)
    df = shadow_rows(session, since, now)
    summary = shadow_report(df, now, label_delay_days=label_delay_days, min_frauds=min_frauds)
    report = MonitoringReport(
        kind="shadow",
        window_start=since,
        window_end=now,
        model_version=summary.get("shadow_model_version"),
        status=summary["status"],
        summary=summary,
    )
    return save_report(session, report)


def _print_shadow(r: MonitoringReport) -> None:
    s = r.summary
    print(f"shadow [{r.status}] v{s.get('shadow_model_version')}: {s.get('reason', '')}")
    if "live" in s:
        print(f"  live: {s['live']}")
    if "labelled" in s:
        lab = s["labelled"]
        print(f"  mature rows {s['mature_rows']:,}, confirmed frauds {lab['confirmed_fraud']}")
        for who in ("champion", "shadow"):
            print(f"  {who:9s} {lab[who]}")
    if "recommendation" in s:
        print(f"  -> {s['recommendation']}")


def _print_drift(r: MonitoringReport) -> None:
    s = r.summary
    print(f"drift [{r.status}] {r.window_start:%Y-%m-%d} .. {r.window_end:%Y-%m-%d}: ", end="")
    if r.status == "insufficient_data":
        print(f"{s['n_current']} rows (< {s['min_rows']}), not judged")
        return
    p = s["prediction"]
    print(
        f"{s['n_current']:,} rows, {s['n_drifted']}/{s['n_features']} features drifted "
        f"{s['drifted_features']}, score statistic {p['score_statistic']}, flag rate "
        f"{p['flag_rate']:.2%} (reference {p['reference_flag_rate']:.2%}, ratio vs previous "
        f"window {p['flag_rate_ratio_prev']})"
    )
    if s["version_mismatch"]:
        print(
            f"  WARNING: reference built for model v{s['reference_model_version']}, "
            f"serving {s['current_model_versions']}: rebuild the reference"
        )


def _print_performance(r: MonitoringReport) -> None:
    s = r.summary
    print(f"performance [{r.status}] {len(s['weeks'])} week(s)")
    for w in s["weeks"]:
        if w["status"] == "pending":
            print(f"  {w['week_start']}  pending   {w['scored']:6,} scored, {w['labelled']} labels")
        else:
            print(
                f"  {w['week_start']}  {w['status']:14s} {w['scored']:6,} scored, "
                f"frauds {w['confirmed_fraud']}, recall {w['recall']}, precision "
                f"{w['precision']}, PR-AUC {w['pr_auc']}, coverage {w['flagged_label_coverage']}"
            )


def main(argv: list[str] | None = None) -> int:
    from fraud.db.session import make_engine, make_session_factory
    from fraud.settings import DatabaseSettings

    parser = argparse.ArgumentParser(description="Run the batch monitoring jobs")
    parser.add_argument("job", choices=["drift", "performance", "all", "shadow"])
    parser.add_argument("--reference", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--days", type=int, default=7, help="drift window length")
    parser.add_argument("--min-rows", type=int, default=MIN_ROWS)
    parser.add_argument("--weeks", type=int, default=12, help="performance: weeks to report")
    parser.add_argument("--label-delay-days", type=int, default=LABEL_DELAY_DAYS)
    parser.add_argument("--min-frauds", type=int, default=MIN_FRAUDS)
    parser.add_argument("--shadow-days", type=int, default=60, help="shadow: window length")
    parser.add_argument(
        "--now",
        type=datetime.fromisoformat,
        default=None,
        help="pretend it is this (transaction) time; default: now",
    )
    args = parser.parse_args(argv)

    now = args.now or datetime.now().replace(microsecond=0)
    engine = make_engine(DatabaseSettings().database_url, JOB_STATEMENT_TIMEOUT_MS)
    factory = make_session_factory(engine)
    try:
        with factory() as session:
            refresh_statistics(session)
            if args.job in ("drift", "all"):
                reference, meta = load_reference(args.reference)
                _print_drift(run_drift(session, reference, meta, now, args.days, args.min_rows))
            if args.job in ("performance", "all"):
                _print_performance(
                    run_performance(
                        session, now, args.weeks, args.label_delay_days, args.min_frauds
                    )
                )
            if args.job == "shadow":
                _print_shadow(
                    run_shadow(
                        session, now, args.shadow_days, args.label_delay_days, args.min_frauds
                    )
                )
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
