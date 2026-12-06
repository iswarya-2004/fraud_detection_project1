# Containers (Phase 6)

The whole system runs from one command on one machine with Docker Compose: PostgreSQL, an
MLflow model registry, the prediction API and the analyst dashboard.

> **Scope, honestly:** this is a **local** stack on a development laptop. It proves the
> system can be built, wired and started reproducibly. It is **not** a production deployment:
> no TLS, no secrets manager, no scaling, no resource limits, MLflow has no login. See
> [Known limitations](#7-known-limitations).

---

## 1. Quick start

```powershell
copy .env.example .env                 # then replace every "change-me" value
docker compose up -d --build --wait    # build 3 images, start 4 services, wait until healthy

# First run only: the new registry is empty, so the API reports "not ready" (503).
python -m fraud.training.publish --check   # copy champion: local registry -> http://127.0.0.1:5000
docker compose restart api

python scripts/smoke_test.py           # end-to-end check, exit code 0 = all passed
```

| Service | URL (this machine only) | Image |
|---|---|---|
| API (Swagger UI) | http://127.0.0.1:8000/docs | `docker/api.Dockerfile` |
| Dashboard | http://127.0.0.1:8501 | `docker/dashboard.Dockerfile` |
| MLflow UI | http://127.0.0.1:5000 | `docker/mlflow.Dockerfile` |
| PostgreSQL | 127.0.0.1:5433 | `postgres:16` |

Everyday commands:

```powershell
docker compose ps                  # status + health of each service
docker compose logs -f api         # follow the API's JSON logs
docker compose up -d --build api   # rebuild + replace one service after a code change
docker compose down                # stop everything; data volumes are KEPT
docker compose down -v             # stop AND DELETE all data (database, registry, logs)
docker compose up -d db            # only the database, for running the API outside Docker
```

---

## 2. Architecture

```mermaid
flowchart LR
    U[Analyst browser] -->|:8501| D[dashboard<br/>Streamlit]
    C[API client] -->|:8000 + X-API-Key| A[api<br/>FastAPI + uvicorn x2]
    D -->|http://api:8000<br/>own API key| A
    A -->|db:5432| P[(db<br/>PostgreSQL 16)]
    A -->|http://mlflow:5000<br/>at startup| M[mlflow<br/>registry + artifacts]
    P --- V1[(pgdata)]
    M --- V2[(mlflowdata)]
    A --- V3[(apilogs)]
```

**Service names are hostnames.** Compose puts all four containers on one private network
with its own DNS, so the API reaches the database at `db:5432`, not `localhost:5432`.
Inside a container, `localhost` means *that container itself*. Mixing these up is the most
common Docker mistake. This is why the API's `DATABASE_URL` and `MLFLOW_TRACKING_URI` are set
in `docker-compose.yml`, and the host-only values in `.env` (which use `127.0.0.1`) are
**not** passed into containers (`environment:` lists each variable instead of `env_file:`).

**Startup order** comes from health checks, not from waiting a fixed number of seconds:

1. `db` and `mlflow` start; each has a health check (`pg_isready`, `GET /health`).
2. `api` starts only when both are **healthy** (`depends_on: condition: service_healthy`).
   It runs `alembic upgrade head` first, then uvicorn.
3. `dashboard` starts only when `api` is healthy.

**Liveness vs readiness.** The Docker health check calls `/health/live` ("is the process
up?"). `/health/ready` additionally needs the model loaded and the database reachable. On a
fresh stack the API is *live but not ready* until a model is published; it does not crash or
serve without a model. Restarting a container that is merely not ready would not help, which
is why the Docker health check uses liveness.

---

## 3. The images

All three follow the same rules:

| Rule | Why |
|---|---|
| `python:3.11-slim` base | Same Python as development (NFR-5); "slim" drops compilers and docs |
| **Multi-stage** build (api, dashboard) | Stage 1 downloads/builds wheels; stage 2 installs only those. Build tools and pip caches never reach the final image |
| Pinned versions (`requirements.txt`, `-c` constraints) | The container runs exactly what was tested |
| **Non-root user** (uid 10001) | A compromised process cannot modify the image or install software |
| `HEALTHCHECK` in each image | Compose (and later any orchestrator) knows when a service is actually usable |
| **Allow-list `.dockerignore`** | Only `src/`, `migrations/`, configs and requirements are sent to the build. `.env`, `data/` (~770 MB), `mlflow.db` and private documents cannot leak into an image |
| `exec` / JSON-form `CMD` | The server is PID 1 and receives `docker stop`'s signal, so it shuts down cleanly |

Two Linux adjustments, because `requirements.txt` was compiled on Windows:

- `pywin32` (Windows-only, pulled in by MLflow's `docker` dependency) is removed.
- `xgboost` is installed as **`xgboost-cpu`** (same version, same Python package). On Linux,
  plain `xgboost` also installs ~420 MB of NVIDIA CUDA libraries for GPU training.

### Sizes (measured, `docker image inspect`, uncompressed)

| Image | Size | Notes |
|---|---|---|
| `fraud-detection/api` | **708 MB** | Was 1,593 MB before the `xgboost-cpu` switch |
| `fraud-detection/dashboard` | 325 MB | Only Streamlit, Plotly, httpx, pandas: no ML libraries |
| `fraud-detection/mlflow` | 291 MB | |
| `postgres:16` | 153 MB | Official image |

The API image is still larger than it needs to be: it installs the whole `requirements.txt`,
which also contains the dashboard's Streamlit and Plotly, and MLflow's full server
dependencies (the API only needs MLflow's client side to load the model). Splitting serving dependencies into their own file
is a listed improvement. Largest remaining packages: llvmlite (via SHAP's numba) 173 MB,
pyarrow 170 MB, scipy 113 MB.

### Memory at idle (measured, `docker stats`)

| Container | RAM |
|---|---|
| api (2 uvicorn workers, each with its own model copy) | ~565 MB |
| mlflow | ~380 MB |
| dashboard | ~66 MB |
| db | ~40 MB |

MLflow 3 used **2.08 GB** at first: by default it starts a background job system
(10 extra Python processes) for its GenAI evaluation features. `docker/mlflow.Dockerfile`
sets `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` and runs one web worker.

---

## 4. The model registry in a container

The development registry (`mlflow.db` + `mlruns/`) records artifact locations as Windows
paths such as `file:///D:/aiml/...`. A Linux container cannot open those. Copying the files
and rewriting paths would be fragile, so the champion is **re-published** instead:

```
python -m fraud.training.publish --check
```

[`publish.py`](../src/fraud/training/publish.py) loads `fraud-detector@champion` from the
local registry, logs it again into the container's registry (which stores it on the
`mlflowdata` volume), copies the `threshold` tag and other tags, records
`published_from_version`, and moves `@champion`. `--check` then loads the copy back over HTTP
and compares scores.

**Measured:** source v1 → target v1, threshold 0.404119, **max score difference 0.00e+00**
on 2,000 validation rows, 85 s.

The MLflow server runs with `--serve-artifacts`: clients upload and download model files
*through the server over HTTP*, so the API container needs no shared disk with MLflow.
`--allowed-hosts` lists `mlflow:5000`, because MLflow 3 rejects requests whose `Host` header
it does not recognise (protection against DNS-rebinding attacks).

---

## 5. End-to-end smoke test (Step 6.3)

[`scripts/smoke_test.py`](../scripts/smoke_test.py) runs against a running stack and
follows the guide's flow: *stack up → dashboard loads → predict → feedback → DB row has a
label*. It exits non-zero if any check fails, so a CD pipeline can reuse it.

| # | Check | How |
|---|---|---|
| 1 | api live | `GET /health/live`, retried until `--wait` seconds |
| 2 | api ready | `GET /health/ready`: model loaded **and** database reachable |
| 3 | dashboard health | `GET :8501/_stcore/health` |
| 4 | dashboard → api | Runs [`selfcheck.py`](../src/fraud/dashboard/selfcheck.py) **inside** the dashboard container with its real `API_URL` and key (readiness + an authenticated call) |
| 5 | predict | `POST /v1/predict` with a random new card |
| 6 | feedback | `POST /v1/feedback/{id}` → 201 (retries briefly: the prediction is saved by a background task) |
| 7 | duplicate label refused | Second label → 409, which proves the feedback row exists in the database |
| 8 | label visible | `GET /v1/predictions` shows `label=False` for that prediction, where the dashboard reads it |

Why check 4 exists: Streamlit renders pages over a websocket, so "the dashboard URL returns
200" only proves the Streamlit server is up, not that it can reach the API. The first full
run actually failed this check: the dashboard image had been built before `selfcheck.py`
was written. That is exactly the kind of stale-image problem a smoke test should catch.

Last run (all 8 passed):

```
[PASS] api live
[PASS] api ready: {'model': 'ok', 'database': 'ok'}
[PASS] dashboard health: ok
[PASS] dashboard -> api: OK dashboard -> http://api:8000: ready=ready model=fraud-detector v1
[PASS] predict: HTTP 200
[PASS] feedback: HTTP 201
[PASS] duplicate label refused: HTTP 409
[PASS] label visible via /v1/predictions: label=False
8/8 checks passed
```

The label was also confirmed directly in PostgreSQL (`predictions JOIN feedback`).

**Persistence check:** after `docker compose down` and `up` (volumes kept), the API loaded
the model from the registry volume, the history and labels were still in the database,
and the smoke test passed again. Cold start to all four healthy: **43 s**.

---

## 6. Measured numbers

All on the same 14-core Windows 11 laptop (Docker Desktop, WSL 2), single runs.

| What | Result |
|---|---|
| First build of all images | > 10 min (downloads every wheel; not timed exactly) |
| Rebuild API image after a dependency change | 430 s |
| Rebuild + replace after a code-only change | ~65–70 s (dependency layers cached) |
| `docker compose up` cold → all healthy | 43 s |
| API restart → ready (model loaded from registry) | ~12 s |
| Latency, 300 sequential requests, server-side | p50 **87 ms**, p95 **125 ms**, p99 170 ms |
| Latency, client round trip | p50 101 ms, p95 140 ms |

**NFR-1 (p95 < 100 ms) is still not met.** The containerised API was faster than the same
code running on Windows in Phase 4 (server p95 220 ms). The likely reasons are Linux builds
of the numeric libraries and no Windows → Docker network hop for the database query, but
this was **not** isolated by an experiment. Planned fix: vectorise the history features
([api.md §6](api.md#6-latency-nfr-1-p95--100-ms-honest-status-not-met-on-this-laptop)).

---

## 7. Known limitations

| Limitation | Why it matters | What a real deployment would do |
|---|---|---|
| Secrets are environment variables from `.env` | Visible to anyone who can run `docker inspect` | A secrets manager (Vault, cloud secret store) or Docker secrets |
| No TLS; ports bound to `127.0.0.1` only | Fine on one laptop, unsafe on a network | TLS-terminating reverse proxy / load balancer |
| MLflow has no authentication | Anyone who can reach port 5000 can change `@champion` | Auth in front of MLflow, or a managed registry |
| MLflow metadata in SQLite | Single-writer, single container | PostgreSQL backend store + object storage (S3/GCS) for artifacts |
| `alembic upgrade` runs when the API starts | Two API replicas starting together would race | Run migrations as a separate one-off job before rolling out |
| One API container, no resource limits | No redundancy; one runaway process can starve the others | Replicas behind a load balancer, CPU/memory limits |
| API image carries training/dashboard libraries | Larger image, larger attack surface | Separate `requirements-serving.txt` |
| Base image has known CVEs (flagged by Docker Scout in VS Code: 5 high) | Unpatched OS packages | Image scanning in CI (Phase 7), regular base-image rebuilds |
| First run needs a manual publish + restart | Not fully automatic | CD pipeline publishes the model, then rolls out the API (Phase 7) |
