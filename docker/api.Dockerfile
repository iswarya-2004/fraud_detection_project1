# Step 6.1: the API image. Multi-stage, slim, non-root.
#
#   docker compose build api
#
# Stage 1 (builder) downloads/builds every wheel; stage 2 installs them and nothing else,
# so compilers, pip caches and build files never reach the final image.

# Python 3.11 = the version the dependencies were pinned and tested with (NFR-5).
FROM python:3.11-slim AS builder
WORKDIR /build
COPY requirements.txt .
# requirements.txt was compiled on Windows, so two lines are adjusted for Linux:
# - pywin32 is a Windows-only dependency of the `docker` SDK (via mlflow): dropped.
# - xgboost on Linux pulls ~420 MB of NVIDIA CUDA libraries (GPU training) that a CPU
#   container never uses; xgboost-cpu is the same package and version without them.
RUN sed -i -e '/^pywin32==/d' -e 's/^xgboost==/xgboost-cpu==/' requirements.txt \
    && pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt

FROM python:3.11-slim
# libgomp1: OpenMP runtime that LightGBM's compiled code needs (missing from "slim").
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 appuser
WORKDIR /app
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir --no-index /wheels/* && rm -rf /wheels

COPY pyproject.toml README.md alembic.ini ./
COPY migrations/ migrations/
COPY src/ src/
RUN pip install --no-cache-dir --no-deps -e . \
    && mkdir -p /app/logs /tmp/prometheus-metrics \
    && chown appuser /app/logs /tmp/prometheus-metrics

# PROMETHEUS_MULTIPROC_DIR (Step 9.1): with several uvicorn workers, each process writes
# its metrics to files here and /metrics adds them up (src/fraud/api/metrics.py).
# MLFLOW_HTTP_*: fail fast when the registry is down (Phase 10 game day: the defaults,
# 7 retries with doubling waits, blocked API start-up for ~3 minutes). The API then
# starts without a model (not ready) and retries in the background (fraud.api.main).
ENV PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
    MLFLOW_HTTP_REQUEST_BACKOFF_FACTOR=1 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=30 \
    API_WORKERS=2 \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus-metrics
USER appuser
EXPOSE 8000

# Liveness only (is the process up?). Readiness (model + DB) is /health/ready.
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/live', timeout=4)"

# Old metric files are deleted first: after a restart counters must start from zero
# (Prometheus understands counter resets), not mix in files of dead processes.
# Then migrations, then the server. `exec` makes uvicorn PID 1, so `docker stop`
# reaches it directly and it shuts down cleanly.
CMD ["sh", "-c", "rm -rf \"$PROMETHEUS_MULTIPROC_DIR\"/* && alembic upgrade head && exec uvicorn fraud.api.main:create_app --factory --host 0.0.0.0 --port 8000 --workers ${API_WORKERS}"]
