"""Step 9.1: Prometheus metrics, exposed at GET /metrics.

Prometheus *pulls* ("scrapes") this page every 15 s and stores each number as a time
series. Grafana draws them; alert rules (monitoring/prometheus/alerts.yml) watch them.

Two kinds of metric live here:

1. **Live service metrics**, updated on every request: request latency and status per
   route, predictions per decision, the score distribution, time per scoring stage,
   degraded scoring (no card history), storage failures, whether the model is loaded.
2. **Batch report metrics**: the drift and performance jobs (fraud.monitoring.jobs)
   write their results to the `monitoring_reports` table; ``ReportCollector`` turns
   the latest report of each kind into gauges at scrape time, so the same alerting
   system covers both.

Several worker processes. uvicorn runs API_WORKERS processes. Each would count only its
own requests, and every scrape would reach a random one. In the container
PROMETHEUS_MULTIPROC_DIR is set: each process then writes its numbers to files in that
folder and /metrics adds them all up (prometheus_client "multiprocess mode"). The
folder is emptied at container start (docker/api.Dockerfile). Without the variable
(tests, local `uvicorn`), the normal in-memory registry is used.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Iterator

from prometheus_client import (
    REGISTRY,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    multiprocess,
)
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger("fraud.api.metrics")

# Bucket edges in seconds. Dense around the 100 ms latency target (NFR-1), so the
# p95 estimate near the target is accurate; histogram_quantile interpolates inside a bucket.
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.3, 0.5, 1, 2.5, 5, 10)
STAGE_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1, 5)
SCORE_BUCKETS = tuple(round(i / 20, 2) for i in range(1, 21))  # 0.05, 0.10, ..., 1.0

REQUEST_DURATION = Histogram(
    "fraud_http_request_duration_seconds",
    "HTTP request duration inside the API (excludes the network)",
    ["method", "route", "status"],
    buckets=LATENCY_BUCKETS,
)
PREDICTIONS = Counter(
    "fraud_predictions_total", "Scored transactions", ["decision", "model_version"]
)
SCORE = Histogram(
    "fraud_prediction_score", "Risk score of scored transactions", buckets=SCORE_BUCKETS
)
STAGE_DURATION = Histogram(
    "fraud_scoring_stage_seconds",
    "Time per scoring stage (one observation per request)",
    ["stage"],
    buckets=STAGE_BUCKETS,
)
HISTORY_UNAVAILABLE = Counter(
    "fraud_history_unavailable_total",
    "Transactions scored WITHOUT card history because the history query failed",
)
PERSIST_FAILURES = Counter(
    "fraud_persist_failures_total",
    "Predictions that could not be stored in the database (written to the fallback file)",
)
# livemin: across live worker processes, report the LOWEST value, so one worker without
# a model is enough to show 0.
MODEL_LOADED = Gauge(
    "fraud_model_loaded",
    "1 if this API has a model loaded",
    multiprocess_mode="livemin",
)
MODEL_INFO = Gauge(
    "fraud_model_info",
    "Always 1; the label says which model version is serving",
    ["model_version"],
    multiprocess_mode="livemax",
)
# Phase 10 shadow mode. Comparing these with fraud_predictions_total shows, live, how
# differently the challenger would decide (e.g. its flag rate) before anyone promotes it.
SHADOW_INFO = Gauge(
    "fraud_shadow_model_info",
    "Always 1; the label says which model version runs in shadow mode",
    ["model_version"],
    multiprocess_mode="livemax",
)
SHADOW_PREDICTIONS = Counter(
    "fraud_shadow_predictions_total",
    "Decisions the shadow model WOULD have made (never acted on)",
    ["decision", "model_version"],
)
SHADOW_FAILURES = Counter(
    "fraud_shadow_failures_total",
    "Transactions the shadow model failed to score (the response was not affected)",
)


def route_label(scope: dict) -> str:
    """The route TEMPLATE (/v1/feedback/{prediction_id}), never the raw path.

    Raw paths contain IDs: every new ID would create a new time series in Prometheus
    ("cardinality explosion") until it runs out of memory. Unknown paths share one label.

    Built from the real path with each path-parameter value put back as `{name}`: the
    matched route object alone is not enough (FastAPI 0.165 keeps an included router's
    routes without their "/v1" prefix).
    """
    if "route" not in scope:
        return "unmatched"
    values = {str(v): k for k, v in scope.get("path_params", {}).items()}
    parts = [f"{{{values[p]}}}" if p in values else p for p in scope["path"].split("/")]
    return "/".join(parts)


def observe_request(method: str, route: str, status: int, seconds: float) -> None:
    REQUEST_DURATION.labels(method, route, str(status)).observe(seconds)


def set_model(version: str | None) -> None:
    MODEL_LOADED.set(1 if version is not None else 0)
    if version is not None:
        MODEL_INFO.labels(version).set(1)


# --- Batch report metrics -----------------------------------------------------------------


def _gauge(name: str, doc: str, value, labels: dict | None = None) -> GaugeMetricFamily | None:
    if value is None:
        return None
    g = GaugeMetricFamily(name, doc, labels=list(labels) if labels else None)
    g.add_metric(list(labels.values()) if labels else [], float(value))
    return g


def report_metrics(drift: dict | None, performance: dict | None) -> list[Metric]:
    """Gauges from the latest drift and performance reports (dicts from report_to_dict)."""
    out: list[GaugeMetricFamily | None] = []
    ts = GaugeMetricFamily(
        "fraud_monitoring_report_timestamp_seconds",
        "When the latest report of each kind was written (Unix time)",
        labels=["kind"],
    )
    for kind, report in (("drift", drift), ("performance", performance)):
        if report is not None:
            ts.add_metric([kind], report["created_at"].timestamp())
    out.append(ts)

    if drift is not None and drift["status"] != "insufficient_data":
        s = drift["summary"]
        out.append(
            _gauge(
                "fraud_drift_share_drifted",
                "Share of model features whose distribution drifted vs the reference",
                s["share_drifted"],
            )
        )
        feat = GaugeMetricFamily(
            "fraud_drift_feature_statistic",
            "Drift statistic per feature (drifted when above its threshold)",
            labels=["feature", "method"],
        )
        for f in s["features"]:
            feat.add_metric([f["feature"], f["method"]], f["statistic"])
        out.append(feat)
        p = s["prediction"]
        out.append(
            _gauge(
                "fraud_drift_score_statistic",
                "Drift statistic of the risk-score distribution vs the reference",
                p["score_statistic"],
            )
        )
        out.append(_gauge("fraud_flag_rate", "Share flagged (review + block)", p["flag_rate"]))
        out.append(
            _gauge(
                "fraud_flag_rate_ratio_previous",
                "Flag rate this window / the window before (2 = doubled; weekly by default)",
                p["flag_rate_ratio_prev"],
            )
        )

    if performance is not None:
        latest = performance["summary"].get("latest_mature_week")
        if latest is not None:
            for key, doc in (
                ("recall", "Recall of the latest mature week (labelled data)"),
                ("precision", "Precision of flagged, labelled transactions, latest mature week"),
                ("pr_auc", "PR-AUC of the latest mature week (labelled data)"),
                ("confirmed_fraud", "Confirmed frauds in the latest mature week"),
            ):
                out.append(_gauge(f"fraud_performance_{key}", doc, latest.get(key)))
    return [m for m in out if m is not None]


class ReportCollector(Collector):
    """Reads the latest reports from the database at scrape time (cached for 30 s)."""

    CACHE_SECONDS = 30.0

    def __init__(self, factory: sessionmaker[Session]) -> None:
        self.factory = factory
        self._lock = threading.Lock()
        self._cached: list[Metric] = []
        self._cached_at = float("-inf")

    def collect(self) -> Iterator[Metric]:
        with self._lock:
            if time.monotonic() - self._cached_at > self.CACHE_SECONDS:
                self._cached = self._load()
                self._cached_at = time.monotonic()
            yield from self._cached

    def _load(self) -> list[Metric]:
        from fraud.db.repository import latest_report, report_to_dict

        try:
            with self.factory() as session:
                drift = latest_report(session, "drift")
                perf = latest_report(session, "performance")
                return report_metrics(
                    report_to_dict(drift) if drift else None,
                    report_to_dict(perf) if perf else None,
                )
        except Exception as exc:  # metrics must never break because the DB is down
            logger.warning("report_metrics_unavailable", extra={"error_type": type(exc).__name__})
            return []


def render(reports: ReportCollector) -> bytes:
    """The /metrics page: live service metrics (all workers) + batch report metrics."""
    if os.environ.get("PROMETHEUS_MULTIPROC_DIR"):
        live = CollectorRegistry()
        multiprocess.MultiProcessCollector(live)
    else:
        live = REGISTRY
    extra = CollectorRegistry()
    extra.register(reports)
    return generate_latest(live) + generate_latest(extra)
