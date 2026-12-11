# Intelligent Fraud Detection & Risk Prediction System

[![CI](https://github.com/iswarya-2004/fraud_detection_project1/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/iswarya-2004/fraud_detection_project1/actions/workflows/ci.yml)

A production-oriented machine learning project that **scores card transactions for fraud risk**, explains each score, and is designed to be monitored and retrained as fraud patterns change.

> **Project status: all 10 phases built and rehearsed locally; Phase 10 (retraining, champion/challenger, shadow mode, game day) is the latest.** Phase 8 deployment is ready but no real server exists yet.
> A tuned LightGBM pipeline is registered in MLflow as `fraud-detector@champion` and served by a FastAPI service. The service returns a risk score, a decision (approve / review / block) and the top 5 SHAP reasons, and stores every prediction and label in PostgreSQL. A Streamlit dashboard (score + SHAP waterfall, review queue, monitoring) uses only the API ([`docs/dashboard.md`](docs/dashboard.md)). All four services (PostgreSQL, MLflow, API, dashboard) start with one `docker compose up` and pass an end-to-end smoke test ([`docs/containers.md`](docs/containers.md)). This is a **local** stack, not a production deployment. CI runs lint, tests against real Postgres, a model quality gate and the smoke test on every pull request; CD pushes SHA-tagged images to GHCR after CI passes on `main` ([`docs/cicd.md`](docs/cicd.md)). Deployment to a single Ubuntu server is ready: Caddy HTTPS, a firewalled server, deploy-by-SHA with verification and automatic rollback ([`docs/deployment.md`](docs/deployment.md)). It has been rehearsed on this laptop only; **no public server exists yet**. Monitoring (Phase 9): Prometheus + Grafana for live service metrics, weekly drift and delayed-label performance reports, 12 unit-tested alert rules (11 from Phase 9, 1 from the Phase 10 game day) and a runbook ([`docs/monitoring.md`](docs/monitoring.md)). It has been rehearsed with replayed real traffic, but alerts are not delivered to anyone yet. A rehearsal found that batch scoring loses card history above ~130 cards per request ([monitoring.md §7.1](docs/monitoring.md#71-batch-scoring-loses-card-history-bug-since-phase-4-found-in-this-phase)). Retraining (Phase 10): a rolling-window challenger must beat the champion on the same holdout (card-bootstrap PR-AUC gain, cost, recall, workload), can run in shadow mode on live traffic, and is promoted or rolled back by moving a registry alias ([`docs/retraining.md`](docs/retraining.md)). A failure game day of 10 scenarios led to 5 fixes, among them a database circuit breaker and automatic model-load retry ([runbook](docs/runbook.md#game-day-step-103-2026-12-06-and-2026-12-10)). The latency target (p95 < 100 ms) is **not met** (p95 125 ms in the container); see [`docs/containers.md`](docs/containers.md#6-measured-numbers). Every feature below is marked as either ✅ **Done** or 🔜 **Planned**. See [Project Status](#10-project-status).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Tech Stack](#4-tech-stack)
5. [Project Structure](#5-project-structure)
6. [Setup Instructions](#6-setup-instructions)
7. [How It Works](#7-how-it-works)
8. [Evaluation Metrics](#8-evaluation-metrics)
9. [Future Improvements](#9-future-improvements)
10. [Project Status](#10-project-status)

---

## 1. Project Overview

### What the system will do

When a customer pays with a card, the system will:

1. Receive the transaction details.
2. Compute a **fraud probability (risk score)** between 0 and 1.
3. Turn that score into a **decision**: *approve*, *review*, or *block*, using a business-chosen threshold.
4. Return the **top reasons** behind the score so a fraud analyst can understand it.
5. Store every prediction so it can later be compared with confirmed fraud labels (chargebacks).

### Why we are building it

Rule-based fraud systems (for example, "block if the amount is above a fixed limit") are easy to understand, but they:

- miss new fraud patterns, because fraudsters learn the rules and avoid them, and
- block many genuine customers, which causes frustration and lost revenue.

An ML model can combine many weak signals (amount, time, merchant category, the customer's recent behaviour) into one risk score. The business can then tune that score to balance **catching fraud** against **customer friction**.

📄 The full problem framing is in [`docs/problem.md`](docs/problem.md).

---

## 2. Problem Statement

Fraud is a **rare event**: only a small fraction of transactions are fraudulent. The system has to do two things at once:

| Goal | Risk if ignored |
|---|---|
| **Catch fraudulent transactions**, especially high-value ones | Direct financial loss through chargebacks |
| **Avoid blocking legitimate customers** | Declined payments, unhappy customers, lost sales |

### How the system approaches this

- **ML framing:** supervised **binary classification**: `1 = Fraudulent`, `0 = Legitimate`.
- **Score, not just a label:** the model outputs a **probability**, so transactions can be **ranked** by risk.
- **Business-controlled threshold:** the cut-off is chosen from business costs and review capacity, **not** a default of `0.5`. It can be adjusted without retraining.
- **Tiered decisions:** low risk is approved, medium risk is sent for review or step-up verification, and high risk is blocked.

| Error | Meaning | Impact |
|---|---|---|
| False Positive | Legitimate transaction flagged as fraud | Customer friction, lost sale, analyst time |
| False Negative | Fraud approved as legitimate | Direct financial loss |

Because these two errors have **different costs**, accuracy is not a useful metric here. See [Evaluation Metrics](#8-evaluation-metrics).

---

## 3. Project Objectives

| # | Objective | Status |
|---|---|---|
| O1 | Frame the business problem as an ML problem, with clear metrics, constraints and assumptions | ✅ Done ([`docs/problem.md`](docs/problem.md)) |
| O2 | Set up a reproducible project: virtual environment, pinned dependencies, linting, pre-commit hooks | ✅ Done (Step 0.4) |
| O3 | Understand and validate the data; split it by **time** to avoid leakage | ✅ Done (Phase 1) |
| O4 | Engineer features that can be computed identically in training and serving | ✅ Done (Phase 2) |
| O5 | Train and compare models against a simple baseline using imbalance-aware metrics | ✅ Done (Phase 3) |
| O6 | Choose an operating threshold based on business costs or a false-positive budget | ✅ Done (cost-based; FP cost is an assumption) |
| O7 | Explain individual predictions (top contributing features) | ✅ Done (top 5 SHAP reasons in every API response) |
| O8 | Serve predictions through an API with logging, tests, and containers | ✅ Done (Phases 4 and 6, local) |
| O9 | Monitor drift and performance, and retrain when needed | 🔜 Planned |

---

## 4. Tech Stack

The stack follows the project guide. A tool is marked ✅ only once it is installed and configured in this repository. Exact versions are pinned in [`requirements.txt`](requirements.txt) and [`requirements-dev.txt`](requirements-dev.txt).

### Core (Foundations and modelling)

| Tool | Purpose | Status |
|---|---|---|
| **Python 3.11+** | Main language for the ML ecosystem | ✅ In use (`requires-python = ">=3.11"`) |
| **venv + pip + pip-tools** | Isolated environment; `pip-compile` turns `requirements*.in` into fully pinned `requirements*.txt` | ✅ In use |
| **Pandas** | Loading and transforming tabular transaction data | ✅ Installed (not yet used in code) |
| **NumPy** | Fast numerical operations | ✅ Installed (not yet used in code) |
| **Scikit-learn** | Preprocessing pipelines, baseline models, metrics | ✅ Installed (not yet used in code) |
| **Jupyter** | Exploration only; production logic lives in `src/` | ✅ In use (`notebooks/01_eda.ipynb`) |
| **PyArrow** | Fast Parquet storage for the train/valid/test splits | ✅ In use |
| **Matplotlib** | EDA charts | ✅ In use |
| **Kaggle CLI** | Reproducible dataset download | ✅ In use |

### Code quality

| Tool | Purpose | Status |
|---|---|---|
| **Ruff** | Fast linter and formatter (replaces flake8, black, isort); configured in `pyproject.toml` | ✅ Configured |
| **pre-commit** | Runs Ruff and file-hygiene checks before each Git commit; configured in `.pre-commit-config.yaml` | ✅ Configured |
| **pytest** | Unit and integration tests; configured in `pyproject.toml` | ✅ Configured (1 smoke test) |

### Later phases (per the project roadmap)

| Area | Tools | Status |
|---|---|---|
| Imbalance & boosting | imbalanced-learn, XGBoost, LightGBM | ✅ In use |
| Tuning & tracking | Optuna, MLflow (tracking + model registry) | ✅ In use |
| Explainability | SHAP | ✅ In use |
| Serving & storage | FastAPI, Pydantic, PostgreSQL (Docker), SQLAlchemy, Alembic | ✅ In use (local) |
| Dashboard | Streamlit, Plotly | ✅ In use (local) |
| Monitoring | Prometheus, Grafana, prometheus-client; drift statistics with SciPy (Evidently does not import with pandas 3, see [monitoring.md §3](docs/monitoring.md#3-drift-step-92)) | ✅ In use (local) |
| Delivery | Docker, Docker Compose | ✅ In use (local) |
| Deployment | Ubuntu VM, Caddy (automatic HTTPS), DuckDNS, SSH from GitHub Actions | ✅ Built, rehearsed locally (no server yet) |
| CI/CD | GitHub Actions, GitHub Container Registry (GHCR) | ✅ Written (Phase 7) |

---

## 5. Project Structure

### Current structure (actual)

```text
fraud-detection/
├── .github/workflows/        # ci.yml (lint, tests, quality gate, Trivy scan, smoke test), cd.yml (images → GHCR)
├── .github/dependabot.yml    # Weekly update PRs: pip, Docker base images, GitHub Actions
├── configs/                  # best_params_lgbm.json (champion recipe), quality_gate.json (CI reference)
├── data/                     # NOT committed; only the .gitkeep placeholders are tracked
│   ├── raw/                  # fraudTrain.csv, fraudTest.csv: never modified
│   ├── interim/              # train/valid/test.parquet (time-based split)
│   ├── processed/            # cleaned splits + point-in-time history features
│   └── reference/            # drift reference (python -m fraud.monitoring.reference)
├── docs/
│   ├── problem.md            # Problem framing: business goal, ML task, metrics, constraints
│   ├── data_card.md          # Source, licence, SHA-256, stats, known biases, splits
│   ├── eda.md                # EDA questions answered + feature ideas
│   ├── features.md           # Cleaning decisions, feature dictionary, signal check, pipeline
│   ├── leakage_checklist.md  # Why split by time + leakage rules + feature register
│   ├── modeling.md           # Phase 3: baselines, imbalance, CV, selection, tuning, evaluation
│   ├── model_card.md         # One-page summary of the registered model
│   ├── api.md                # Phase 4: endpoints, decisions, parity, latency, database
│   ├── dashboard.md          # Phase 5: pages, architecture, live check, tests
│   ├── containers.md         # Phase 6: Compose stack, images, registry, smoke test, limits
│   ├── cicd.md               # Phase 7: CI jobs, model quality gate, CD to GHCR
│   ├── deployment.md         # Phase 8: server setup, HTTPS, deploy/rollback, secrets, limits
│   ├── monitoring.md         # Phase 9: metrics, drift, delayed-label performance, rehearsal
│   ├── runbook.md            # What to do per alert + the Phase 10 game day results
│   ├── retraining.md         # Phase 10: retrain, promotion gate, promote/rollback, shadow mode
│   ├── interview.md          # Phase 10: the project in interview form (real numbers only)
│   ├── decisions.md          # Phase 11: 12 architecture decision records (ADRs)
│   ├── maintenance.md        # Phase 11: daily/weekly/monthly/quarterly routine, what is automated
│   ├── openapi.json          # Exported API contract (python scripts/export_openapi.py)
│   └── figures/              # EDA charts + Grafana and dashboard screenshots
├── notebooks/
│   └── 01_eda.ipynb          # EDA on the train split only
├── src/
│   └── fraud/
│       ├── __init__.py       # Installable package (exposes __version__)
│       ├── data/
│       │   ├── load.py       # Verify checksums, read CSVs, validate, parse timestamps
│       │   ├── validate.py   # Schema checks that fail loudly on bad data
│       │   ├── split.py      # Time-based train/valid/test split
│       │   └── clean.py      # Types, duplicates, missing values, outliers, PII columns
│       └── features/
│           ├── velocity.py   # Per-card history features using past rows only
│           ├── build.py      # FeatureBuilder: stateless row features (hour, age, distance…)
│           ├── pipeline.py   # FeatureBuilder + ColumnTransformer (linear / tree variants)
│           └── make_dataset.py  # Builds data/processed/* and the train-only signal report
│       ├── training/
│       │   ├── models.py     # Model factories + imblearn pipeline (features → [sampler] → model)
│       │   ├── train.py      # 3.2–3.3: baselines and candidate models
│       │   ├── cv.py         # 3.5: time-series cross-validation
│       │   ├── experiments.py  # 3.4 imbalance + 2.5 feature selection
│       │   ├── tune.py       # 3.6: Optuna tuning
│       │   ├── evaluate.py   # 3.7–3.9: threshold, test-once, SHAP, fairness, registration
│       │   ├── metrics.py    # PR-AUC, recall@FPR, cost curve
│       │   ├── register.py   # MLflow registry + champion alias
│       │   ├── publish.py    # Copy the champion to another registry (e.g. the container's)
│       │   ├── quality_gate.py  # CI: retrain on fixed card sample, fail if PR-AUC regressed
│       │   ├── retrain.py    # Phase 10: rolling-window challenger + promotion gate
│       │   ├── promote.py    # Phase 10: promote / rollback / status (moves registry aliases)
│       │   └── tracking.py   # MLflow setup
│       ├── explain/
│       │   └── shap_utils.py # SHAP values, global importance, top reasons
│       ├── settings.py       # Configuration from environment variables / .env
│       ├── serving/
│       │   ├── features.py   # Request -> training-identical features (card hash, history)
│       │   └── model.py      # Load champion, contract check, score, decide, top-5 reasons
│       ├── db/
│       │   ├── models.py     # Tables: transactions, predictions, feedback
│       │   ├── session.py    # Engine with statement timeout
│       │   ├── repository.py # Velocity query, inserts, feedback, monitoring queries
│       │   ├── seed.py       # Load historical transactions as card history
│       │   └── replay_fallback.py  # Phase 10: load the DB-down fallback file back
│       ├── monitoring/
│       │   ├── summary.py    # Service summary behind the monitoring page
│       │   ├── reference.py  # Phase 9: drift reference (validation period + champion scores)
│       │   ├── drift.py      # Wasserstein / Jensen-Shannon drift, prediction drift
│       │   ├── performance.py # Weekly precision/recall from delayed labels
│       │   ├── shadow.py     # Phase 10: champion vs shadow (challenger) report
│       │   └── jobs.py       # python -m fraud.monitoring.jobs all | shadow (weekly)
│       ├── dashboard/
│       │   ├── Home.py       # streamlit run src/fraud/dashboard/Home.py
│       │   ├── pages/        # 1_Score, 2_Review_Queue, 3_Monitoring
│       │   ├── client.py     # The ONLY way the dashboard reaches data: the API
│       │   ├── charts.py     # Plotly gauge, SHAP waterfall, volume, histogram, latency
│       │   ├── ui.py         # Shared page helpers
│       │   └── selfcheck.py  # Run in the container: can the dashboard reach the API?
│       └── api/
│           ├── main.py       # create_app(): lifespan (load model once), routers, middleware
│           ├── schemas.py    # Pydantic request/response models (422 on bad input)
│           ├── deps.py       # API-key auth, model and DB dependencies
│           ├── errors.py     # One JSON error shape, no stack traces to clients
│           ├── observability.py  # JSON logs, request IDs, safe 500s
│           ├── persistence.py    # Background insert + file fallback when the DB is down
│           ├── metrics.py    # Phase 9: Prometheus metrics (/metrics)
│           ├── shadow.py     # Phase 10: score the shadow model after the response
│           ├── breaker.py    # Phase 10: database circuit breaker
│           └── routers/      # health, predict (+batch, model info), feedback, reports
├── migrations/               # Alembic: every schema change is a versioned migration
├── scripts/
│   ├── latency_check.py      # Measures p50/p95/p99 of a running API
│   ├── simulate_traffic.py   # DEMO traffic (oversampled fraud) + chargeback labels
│   ├── smoke_test.py         # End-to-end check of the running stack (exit code 0 = pass)
│   ├── replay_traffic.py     # Phase 9: replay real test-period weeks through the API
│   ├── drift_backtest.py     # Phase 9: drift rule on every test week
│   ├── skew_check.py         # Phase 10: served vs offline features for the same transactions
│   └── export_openapi.py     # Phase 10: write docs/openapi.json
├── docker/                   # api / dashboard / mlflow Dockerfiles (multi-stage, non-root)
├── deploy/                   # Server: bootstrap.sh, docker-compose.prod.yml, Caddyfile, deploy.sh, monitoring-jobs.sh
├── monitoring/               # Prometheus config + alert rules (with tests), Grafana dashboard
├── reports/                  # Committed results: final metrics, drift backtest, retrain + skew reports
├── tests/
│   ├── conftest.py           # Tiny synthetic fixture (tests never touch real data)
│   ├── test_smoke.py         # Package installs and imports
│   ├── test_load.py          # Checksum verification
│   ├── test_validate.py      # Schema validation catches each kind of bad data
│   ├── test_split.py         # Time ordering, no overlap, no rows lost
│   ├── test_clean.py         # Cleaning decisions
│   ├── test_velocity.py      # Hand-built timeline: no current row, no future rows
│   ├── test_build.py         # Row feature values and edge cases
│   ├── test_pipeline.py      # Allow-list, fit-on-train-only, unseen categories
│   ├── test_metrics.py       # Metrics and cost curve vs brute force
│   ├── test_models.py        # Every model fits; resampling only in fit; CV
│   ├── test_explain_register.py  # SHAP additivity; registry alias + threshold tag
│   ├── test_evaluate.py      # Whole final-evaluation script on synthetic data
│   ├── test_serving.py       # Train/serve parity, history window, contract, decisions, SHAP
│   ├── test_api.py           # Auth, validation, batch, persistence, DB-down fallback, errors
│   ├── test_postgres_integration.py  # Real Postgres: migrations, rows, feedback (opt-in)
│   ├── test_seed.py          # History seeding
│   ├── test_reports.py       # Review-queue + monitoring endpoints, summary maths
│   ├── test_drift.py         # Drift statistics and report rules
│   ├── test_performance.py   # Delayed-label rules (maturity, unknown flags, alert)
│   ├── test_monitoring.py    # API -> stored features -> jobs -> reports -> /metrics
│   ├── test_dashboard.py     # Client<->API contract, charts, every page (AppTest), self-check
│   ├── test_publish.py       # Registry-to-registry copy keeps threshold, tags and alias
│   ├── test_quality_gate.py  # Card sampling, pass/fail rule, reference update, registration
│   ├── test_retrain.py       # Windows, card bootstrap, gate rules, promote/rollback
│   ├── test_shadow.py        # Shadow scoring never affects responses; shadow report
│   ├── test_replay_fallback.py  # Fallback replay: once only, torn lines kept
│   └── test_breaker.py       # Circuit breaker, model-load retry
├── alembic.ini               # Alembic config (the DB URL comes from the environment)
├── docker-compose.yml        # The stack: db, mlflow, api, dashboard (health-checked)
├── .dockerignore             # Allow-list: only code + configs reach an image
├── .env.example              # Every environment variable, with placeholders
├── .gitattributes            # Forces LF line endings (avoids Windows CRLF churn)
├── .gitignore                # Keeps venv, caches, secrets and data out of Git
├── .pre-commit-config.yaml   # Pre-commit hooks: file hygiene, secret detection, Ruff
├── pyproject.toml            # Package metadata + Ruff + pytest configuration
├── requirements.in           # Top-level runtime dependencies (edit this)
├── requirements.txt          # Pinned runtime dependencies (generated; do not edit)
├── requirements-dev.in       # Top-level dev dependencies (edit this)
├── requirements-dev.txt      # Pinned dev dependencies (generated; do not edit)
└── README.md                 # This file
```

### Target structure (planned)

This layout comes from the project guide and will be created step by step. It keeps **exploration** (`notebooks/`) separate from **tested production code** (`src/`).

| Path | Purpose | Status |
|---|---|---|
| `docs/` | Problem framing, data card, EDA, features, leakage checklist, modelling, model card, API, monitoring, runbook | ✅ Done |
| `configs/` | Model recipe and quality-gate reference (JSON); a general YAML config is still planned | 🟡 Partly |
| `.github/workflows/` | CI (lint, tests, quality gate, smoke test) and CD (images to GHCR) | ✅ Written (Phase 7) |
| `data/` | Raw, interim and processed data. **Never committed to Git** | ✅ Folders created and git-ignored |
| `notebooks/` | EDA and experiments only | ✅ `01_eda.ipynb` |
| `src/fraud/` | Installable package root | ✅ Created |
| `src/fraud/data/` | Load, validate and time-split data | ✅ Done |
| `src/fraud/features/` | Feature engineering shared by training and serving | ✅ Done |
| `src/fraud/training/` | Train, tune, evaluate and register models | ✅ Done |
| `src/fraud/explain/` | Per-prediction explanations | ✅ Done |
| `src/fraud/api/`, `serving/`, `db/` | Prediction API, serving logic, database layer | ✅ Done (Phase 4) |
| `src/fraud/dashboard/` | Streamlit analyst dashboard | ✅ Done (Phase 5) |
| `src/fraud/monitoring/` | Service summary, drift and delayed-label performance reports | ✅ Done (Phase 9) |
| `monitoring/` | Prometheus config + alert rules (with promtool tests), Grafana provisioning + dashboard | ✅ Done (Phase 9) |
| `tests/` | Unit, integration and end-to-end tests | ✅ 217 tests (unit + API + real Postgres), 87% coverage + stack smoke test |
| `docker/`, `docker-compose.yml` | Container images and the local stack | ✅ Done (Phase 6) |
| `pyproject.toml` | Package metadata, plus Ruff and pytest configuration | ✅ Done |
| `requirements.txt` / `requirements-dev.txt` | Pinned runtime and development dependencies | ✅ Done |
| `.pre-commit-config.yaml` | Pre-commit hook definitions (Ruff, etc.) | ✅ Done |
| `.gitignore` | Keeps data, virtual environments and secrets out of Git | ✅ Done |
| `.env.example` | Documents required environment variables (real `.env` is never committed) | ✅ Done |

---

## 6. Setup Instructions

### Prerequisites

| Requirement | Check with |
|---|---|
| Python 3.11 or newer | `python --version` |
| Git | `git --version` |

### Step 1: Get the project

```bash
# Once the project is on GitHub:
git clone <your-repo-url>
cd fraud-detection
```

### Step 2: Create a virtual environment

A virtual environment keeps this project's packages separate from other Python projects on your machine.

```bash
python -m venv .venv
```

### Step 3: Activate it

| OS / Shell | Command |
|---|---|
| Windows (PowerShell) | `.\.venv\Scripts\Activate.ps1` |
| Windows (Command Prompt) | `.venv\Scripts\activate.bat` |
| macOS / Linux | `source .venv/bin/activate` |

> **Windows tip:** if PowerShell blocks the activation script, run this once and then try again:
> `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`

When it is active, your prompt shows `(.venv)`.

### Step 4: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt -r requirements-dev.txt   # pinned runtime + dev tools
pip install -e .                                          # install src/fraud in editable mode
```

Check that it worked:

```bash
python -c "import fraud; print(fraud.__version__)"   # prints 0.1.0
```

### Step 6: Enable pre-commit hooks

Pre-commit needs a Git repository. If you are not working from a clone, run `git init -b main` first.

```bash
pre-commit install            # run checks automatically on every commit
pre-commit run --all-files    # run all checks manually once
```

### Step 7: Test, lint and format

```bash
pytest                   # run the test suite
ruff check .             # find lint issues
ruff format .            # auto-format code
```

### Get the data and build the splits

```bash
kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip
python -m fraud.data.load     # verify SHA-256 checksums + schema
python -m fraud.data.split    # write data/interim/{train,valid,test}.parquet
python -m fraud.features.make_dataset   # clean + history features -> data/processed/
```

Details, checksums and known dataset issues are in [`docs/data_card.md`](docs/data_card.md).

### Train, tune, evaluate and register the model

```bash
python -m fraud.training.train                                   # 3.2–3.3: baselines + models (~7 min)
python -m fraud.training.experiments imbalance --model lgbm      # 3.4: imbalance strategies (~13 min)
python -m fraud.training.experiments features --model lgbm \
    --candidates distance_km day_of_week amt_to_card_mean_ratio  # 2.5: feature selection (~11 min)
python -m fraud.training.tune --model lgbm --trials 50 \
    --drop txn_count_1h distance_km day_of_week                  # 3.6: Optuna (~95 min)
python -m fraud.training.evaluate --model lgbm --fp-cost 10      # 3.7–3.9: test once + register
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000   # browse runs at http://127.0.0.1:5000
```

Timings are from a 14-core laptop.

### Run the API (Phase 4)

```powershell
copy .env.example .env                  # then replace every "change-me" value
docker compose up -d db                 # PostgreSQL 16 in Docker
alembic upgrade head                    # create the tables
python -m fraud.db.seed                 # optional: real card history (1.85M rows, ~minutes)
uvicorn fraud.api.main:create_app --factory --port 8000
# Swagger UI: http://127.0.0.1:8000/docs  (send the key in the X-API-Key header)
python scripts/latency_check.py --n 300 # measure latency against the running API
```

Endpoints, decision bands, error format and the latency analysis are in [`docs/api.md`](docs/api.md).

### Run the dashboard (Phase 5)

```powershell
streamlit run src/fraud/dashboard/Home.py      # needs the API running; open http://localhost:8501
python scripts/simulate_traffic.py --n 400     # optional: demo traffic so the queue isn't empty
```

### Run everything in Docker (Phase 6)

```powershell
docker compose up -d --build --wait            # db, mlflow, api, dashboard, prometheus, grafana
python -m fraud.training.publish --check       # first run only: copy the model into the stack's registry
docker compose restart api
python scripts/smoke_test.py                   # end-to-end check; exit code 0 = all passed
```

Same URLs as above (API :8000, dashboard :8501, MLflow :5000), plus Grafana :3000 and Prometheus :9090 ([`docs/monitoring.md`](docs/monitoring.md)). Stop the local `uvicorn` / `streamlit` first, because they use the same ports. Details, measured sizes and known limitations: [`docs/containers.md`](docs/containers.md).

### Call the API (examples)

With the stack running (`docker compose up -d --wait`), score one transaction. The key is
any value from `API_KEYS` in your `.env`; the card number below is made up.

```powershell
# PowerShell
$body = @{ cc_num = "4000123412341234"; trans_time = "2021-01-03T23:40:00"; amount = 955.20
           merchant = "Example Store"; category = "shopping_net"; lat = 40.0; long = -75.0
           merch_lat = 40.3; merch_long = -75.4; dob = "1978-06-21" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/predict `
  -Headers @{ "X-API-Key" = "<your key>" } -ContentType "application/json" -Body $body
```

```bash
# bash / curl
curl -s -X POST http://127.0.0.1:8000/v1/predict \
  -H "X-API-Key: <your key>" -H "Content-Type: application/json" \
  -d '{"cc_num":"4000123412341234","trans_time":"2021-01-03T23:40:00","amount":955.20,
       "merchant":"Example Store","category":"shopping_net","lat":40.0,"long":-75.0,
       "merch_lat":40.3,"merch_long":-75.4,"dob":"1978-06-21"}'
```

Real response from the champion (2026-12-11, shortened):

```json
{"score": 0.994847, "decision": "block", "threshold": 0.404119, "block_threshold": 0.97,
 "model_name": "fraud-detector", "model_version": "1",
 "top_features": [
   {"feature": "amt",                  "value": 955.2, "contribution": 10.5568},
   {"feature": "hours_since_prev_txn", "value": null,  "contribution": 2.3743},
   {"feature": "txn_count_24h",        "value": 0,     "contribution": 2.1666},
   {"feature": "is_night",             "value": 1,     "contribution": 1.6751},
   {"feature": "amt_to_card_mean_ratio","value": 1.0,  "contribution": 1.4579}],
 "history_available": true, "latency_ms": 300.47}
```

A $955 online purchase at 23:40 on a card never seen before: blocked. `contribution` is a
SHAP value in log-odds (positive = raises the risk); the score is a **risk ranking, not a
probability**. That first call took 300 ms (cold); see the latency note above. A $23.50
grocery purchase on the same card one minute later scored 0.60 (**review**), because the
$955 is now in that card's 24-hour history. Other endpoints, the error shape and
`/docs` (Swagger UI): [`docs/api.md`](docs/api.md), contract in [`docs/openapi.json`](docs/openapi.json).

### Screenshots (local stack, 2026-12-11)

Grafana, live service metrics + weekly batch reports ([monitoring.md](docs/monitoring.md)).
600 demo transactions were sent just before; the p95 of 268 ms is a freshly started stack
under a burst, and the weekly row shows the last rehearsal reports:

![Grafana dashboard](docs/figures/grafana_dashboard.png)

Dashboard: review queue (highest risk first, SHAP reasons, one-click label) and the
monitoring page with a real weekly drift report (5 of 9 features drifted in the week of
2021-01-18 while recall stayed at 0.95). Its latency chart includes the Dec 10 game day,
when the database was stopped on purpose:

![Review queue](docs/figures/dashboard_review_queue.png)

![Monitoring page](docs/figures/dashboard_monitoring.png)

### Adding or updating a dependency

Never edit `requirements*.txt` by hand. Add the package to the matching `.in` file, then regenerate and reinstall:

```bash
pip-compile --strip-extras requirements.in -o requirements.txt
pip-compile --strip-extras requirements-dev.in -o requirements-dev.txt
pip install -r requirements.txt -r requirements-dev.txt
```

### Step 8: Deactivate when finished

```bash
deactivate
```

---

## 7. How It Works

> All stages are **implemented and rehearsed locally**: serving and the dashboard ([`docs/api.md`](docs/api.md), [`docs/dashboard.md`](docs/dashboard.md)), monitoring ([`docs/monitoring.md`](docs/monitoring.md)) and retraining with a promotion gate ([`docs/retraining.md`](docs/retraining.md)). Retraining is started by a person, not on a schedule (see Project Status). Feature details are in [`docs/features.md`](docs/features.md).

```mermaid
flowchart LR
    A[Data collection] --> B[Validation & time-based split]
    B --> C[Preprocessing & feature engineering]
    C --> D[Model training & tuning]
    D --> E[Evaluation & threshold selection]
    E --> F[Prediction: score + decision + reasons]
    F --> G[Monitoring & feedback labels]
    G -->|retrain: challenger, gate, shadow, promote| D
```

**System architecture** (one server, Docker Compose; only Caddy is reachable from outside):

```mermaid
flowchart LR
    C[Client / payment system] -->|HTTPS, X-API-Key| CA[Caddy<br/>TLS, 1 MB body limit]
    AN[Fraud analyst] -->|HTTPS + password| CA
    CA --> API[FastAPI<br/>2 workers]
    CA --> D[Streamlit dashboard]
    D -->|API key| API
    API -->|history, predictions, labels| PG[(PostgreSQL)]
    API -.->|DB down: fallback file| FB[/fallback.jsonl/]
    API -->|load champion + shadow at start| ML[(MLflow registry<br/>champion / challenger / previous)]
    P[Prometheus] -->|scrape /metrics| API
    G[Grafana] --> P
    J[Weekly jobs<br/>drift, performance, shadow] --> PG
    R[retrain + promote<br/>run by a person] --> ML
```

| Stage | What happens | Why it matters |
|---|---|---|
| **1. Data collection** | Download the transaction dataset and record its source and checksum | Reproducibility: everyone uses the same data |
| **2. Validation & split** | Check the schema and types; split into train, validation and test sets **by time**, not randomly | Prevents future information from leaking into training |
| **3. Preprocessing & features** | Clean the data and build features such as time of day, customer age, distance and transaction velocity | Good features matter more than model choice for tabular data |
| **4. Training** | Train a simple baseline first, then stronger models, while handling class imbalance | The baseline proves later models really add value |
| **5. Evaluation** | Compare models using PR-AUC and recall at a fixed false-positive budget, then pick the threshold | Accuracy is misleading for rare fraud |
| **6. Prediction** | Return the risk score, decision and top reasons for each transaction | Business action plus analyst trust |
| **7. Monitoring** | Track data drift and, once confirmed labels arrive, precision and recall | Fraud patterns change, and models degrade silently |

**Dataset:** the Sparkov-generated *Credit Card Transactions Fraud Detection* dataset on Kaggle (`kartik2112/fraud-detection`, CC0). It has **1,852,394 synthetic transactions** from 2019–2020 with a **0.52% fraud rate**. Because it is synthetic, fraud patterns are cleaner than in real life, and any future model scores must be read with that in mind. See [`docs/data_card.md`](docs/data_card.md) for biases and limitations.

**Key EDA findings** (train split; details in [`docs/eda.md`](docs/eda.md)):
- About 85% of fraud happens between 22:00 and 04:00.
- Median fraud amount is $397, vs $47 for legitimate transactions.
- Online shopping, misc-online and grocery-POS together hold 58% of fraud.
- Fraud arrives in bursts of about 10 transactions per card within about 2 days.

---

## 8. Evaluation Metrics

### Why not accuracy?

With rare fraud, a model that **always predicts "legitimate"** gets very high accuracy while catching **zero** fraud. Accuracy is dominated by the majority class, so we use metrics that focus on the fraud class.

### Confusion matrix

|  | Predicted Fraud | Predicted Legit |
|---|---|---|
| **Actual Fraud** | True Positive (TP) | False Negative (FN) |
| **Actual Legit** | False Positive (FP) | True Negative (TN) |

### Metrics used

| Metric | Formula | Question it answers |
|---|---|---|
| **Precision** | TP / (TP + FP) | Of the transactions we flagged, how many were really fraud? |
| **Recall** | TP / (TP + FN) | Of all the real fraud, how much did we catch? |
| **PR-AUC** | Area under the Precision–Recall curve | Across all thresholds, how well does the model rank fraud above legitimate transactions? |
| **Recall @ fixed FP budget** | Recall at the threshold where false positives stay within an agreed limit | If we can only afford to inconvenience a fixed share of good customers, how much fraud do we catch? |

### How they are used

- **PR-AUC** is the main metric for **comparing models**. It is more informative than ROC-AUC on imbalanced data, because a random model scores roughly the fraud rate rather than 0.5.
- **Recall @ fixed FP budget** is the main metric for **choosing the deployable threshold**, because it matches a real business limit (review capacity or acceptable customer friction).
- **Precision, Recall and F1** at the chosen threshold are reported for transparency.

### Results (tuned LightGBM, `fraud-detector` v1)

Test set = the newest 15% (Oct–Dec 2020), **scored once** after every choice was fixed on train (CV) and valid.

| Model | Valid PR-AUC | Test PR-AUC | Test recall @ threshold | Test precision @ threshold |
|---|---|---|---|---|
| Dummy (random) | 0.004 | — | — | — |
| Logistic regression | 0.546 | — | — | — |
| **LightGBM (tuned)** | **0.976** | **0.971** | **96.1%** | **74.8%** |

- **Threshold:** 0.404, chosen on valid to minimise `missed fraud $ + $10 × false alarms`. The $10 is an **assumed** cost (A5).
- **On test, under that assumption:** 888 of 924 frauds caught, 299 false alarms (0.11% of legit transactions), expected cost $12.9k vs $483k with no model.

> ⚠️ **Synthetic data.** These scores reflect the simulator's very clean fraud patterns; real-world performance would be much lower. Scores are a **risk ranking**, not calibrated probabilities. Full analysis: [`docs/modeling.md`](docs/modeling.md) · summary: [`docs/model_card.md`](docs/model_card.md).

---

## 9. Future Improvements

These go beyond the current scope or will be added in later phases.

| Improvement | Description |
|---|---|
| **Alert delivery** | Alertmanager → e-mail or Slack (alerts are only visible in Prometheus/Grafana today) |
| **Automated retraining trigger** | Monthly schedule and `FraudRecallLow` → run `retrain`, open an issue with the report (promotion stays human) |
| **Feature store / per-card cache** | Removes the history race and the per-request history query |
| **High availability** | Two API replicas behind Caddy, managed PostgreSQL with backups |
| **Real-world scale (out of scope)** | Streaming ingestion, a feature store and Kubernetes. Discussed as design options, not built |

---

## 10. Project Status

### ✅ Completed

| Step | Deliverable |
|---|---|
| 0.1 | Problem framing document: [`docs/problem.md`](docs/problem.md) |
| 0.4 | Project skeleton: virtual environment, pinned dependencies, `pyproject.toml`, Ruff, pre-commit, smoke test |
| 1.1 | Dataset download + SHA-256 checksums + [data card](docs/data_card.md) |
| 1.2 | Schema validation on load ([`validate.py`](src/fraud/data/validate.py)) with unit tests |
| 1.3 | EDA notebook + [written findings](docs/eda.md) |
| 1.4 | Time-based 70/15/15 split ([`split.py`](src/fraud/data/split.py)) + [leakage checklist](docs/leakage_checklist.md) |
| 2.1 | Cleaning ([`clean.py`](src/fraud/data/clean.py)) |
| 2.2 | Row features + `FeatureBuilder` ([`build.py`](src/fraud/features/build.py)) |
| 2.3 | Point-in-time velocity features ([`velocity.py`](src/fraud/features/velocity.py)) |
| 2.4 | Feature pipeline: `FeatureBuilder` + `ColumnTransformer` ([`pipeline.py`](src/fraud/features/pipeline.py)) + [feature docs](docs/features.md) |
| 3.1–3.3 | MLflow tracking; baselines (dummy, logistic regression); RF / XGBoost / LightGBM |
| 3.4–3.5 | Imbalance experiment (class weights win) with 5-fold time-series CV |
| 2.5 | Feature selection: dropped 3 features with no CV loss |
| 3.6 | Optuna tuning, 50 trials ([`best_params_lgbm.json`](configs/best_params_lgbm.json)) |
| 3.7–3.9 | Cost-based threshold, test scored once, SHAP, fairness check, [model card](docs/model_card.md), registered `fraud-detector@champion` |
| 4.1–4.3 | FastAPI app: settings, `/health/live` + `/health/ready`, Pydantic schemas, champion loaded once at startup, `/v1/predict` + batch (≤1,000) |
| 4.4 | PostgreSQL in Docker, SQLAlchemy tables, 2 Alembic migrations (tables; covering index) |
| 4.5 | Background persistence with file fallback, `/v1/feedback/{id}`, velocity query (train/serve parity proven on real data) |
| 4.6 | API-key auth, one JSON error shape, structured JSON logs with request IDs and per-stage timings |
| 4.7 | 145 tests (4 against real Postgres), 82% coverage of `src/` |
| 5.1 | Score page: form → API → score gauge + SHAP waterfall (API now returns `base_value` / `log_odds`) |
| 5.2 | Review queue: unlabelled flagged predictions, 🚩 Fraud / ✅ Legit → `/v1/feedback` |
| 5.3 | Monitoring page: volume, score distribution, latency vs target, labels; 174 tests, 85% coverage |
| 6.1 | Multi-stage, non-root API image with health check (708 MB after switching to `xgboost-cpu`) |
| 6.2 | Compose stack: PostgreSQL, MLflow registry, API, dashboard; health-gated startup; champion re-published into the stack (identical scores) |
| 6.3 | End-to-end smoke test (8 checks, incl. dashboard → API from inside its container); 179 tests, 83% coverage |
| 7.1 | CI workflow: pre-commit lint, 188 tests with real Postgres and an 80% coverage floor (rehearsed on clean Linux: 86% coverage) |
| 7.2 | Model quality gate: fixed 25%-of-cards sample, validation PR-AUC 0.9623 reference, ±0.01; catches simulated feature/parameter regressions |
| 7.3 | CD workflow: after green CI on `main`, push api/dashboard/mlflow images to GHCR tagged with the Git SHA + `latest` |
| 8.1 | `deploy/bootstrap.sh`: updates, Docker, non-root deploy user, key-only SSH, ufw 22/80/443, fail2ban (tested on fresh Ubuntu 24.04, idempotent) |
| 8.2 | Production Compose + Caddy: automatic HTTPS, dashboard behind a password, only Caddy public; amd64 + arm64 images |
| 8.3 | `deploy.sh` + `deploy.yml`: deploy by SHA, verify through HTTPS, automatic rollback (rehearsed: bad version rolled back in 43 s) |
| 9.1 | Prometheus metrics at `/metrics` (route templates, multi-worker), Prometheus + Grafana in both stacks, provisioned dashboard |
| 9.2 | Drift reference + weekly drift job (data + prediction drift); backtest: alert fires every test week on seasonal card activity while recall stayed ≥ 0.92 |
| 9.3 | Weekly performance from delayed labels (maturity, unknown flags); matches an independent SQL check exactly |
| 9.4 | 11 alert rules with promtool unit tests in CI, [runbook](docs/runbook.md); rehearsed: drift, flag-rate, degraded-scoring and storage alerts fired |
| 10.1 | `fraud.training.retrain`: 12-month rolling window, threshold slice, 6-week holdout; real retrain did **not** beat v1 (PR-AUC 0.9681 vs 0.9686) and was rejected |
| 10.2 | Promotion gate (card bootstrap, cost, recall, workload), `promote`/`rollback` via aliases, shadow mode (migration `b7e2c4a91f30`); shadow on 47,522 replayed transactions agreed with the offline gate |
| 10.3 | Game day, 10 scenarios: 5 fixes (circuit breaker, model-load retry, fallback replay tool, 1 MB body limit, 422 alert) and 2 documented findings (history race, labels for retraining) |
| 10.4 | README + architecture diagram, [retraining](docs/retraining.md), [runbook game day](docs/runbook.md), [interview notes](docs/interview.md), [`openapi.json`](docs/openapi.json); 247 tests, 85% coverage |
| 11 | End-of-project checklist: CI badge, API examples, screenshots, [ADRs](docs/decisions.md), [maintenance routine](docs/maintenance.md), Dependabot, Trivy image scan in CI (0 CRITICAL; all HIGH come from the base image), interview answers; fixed report endpoints cancelled by the 200 ms scoring timeout; 252 tests (5 need real Postgres), 86% coverage ([api.md](docs/api.md#bug-found-in-phase-11-report-reads-cancelled-by-the-scoring-timeout)) |
| 0.2–0.3 | Tools in daily use (Docker Desktop, VS Code, Git); branch + pull-request workflow used for every phase (PRs #2–#9) |
| — | Project README (this file) |

### 🔜 Next up

| Step | Deliverable |
|---|---|
| 7.x | Protect `main` with required checks ([cicd.md §4](docs/cicd.md#4-one-time-repository-setting-github-web-ui)) |
| 8.x | Create the server and go live ([deployment.md §2–5](docs/deployment.md#2-step-81-get-a-server)): VM, DuckDNS, `.env`, publish model, first deploy, GitHub environment |
| — | Fix batch scoring losing card history above ~130 cards ([monitoring.md §7.1](docs/monitoring.md#71-batch-scoring-loses-card-history-bug-since-phase-4-found-in-this-phase)) |
| — | Deliver alerts (Alertmanager → e-mail/Slack); refine the drift rule on validation data |
| — | Meet NFR-1 latency: vectorise `add_velocity` (container p95 is 125 ms; [containers.md §6](docs/containers.md#6-measured-numbers)) |
| — | Slimmer API image: separate serving dependencies ([containers.md §3](docs/containers.md#3-the-images)) |
| — | Score calibration on a separate recent window (see [model card](docs/model_card.md)) |
| — | Scheduled retraining (monthly) with labels exported from the `feedback` table ([retraining.md §5](docs/retraining.md#5-what-is-automated-what-is-not)) |
| — | History race: write a card's transaction before responding, or a per-card cache ([monitoring.md §7](docs/monitoring.md)) |
| — | Review-queue index on `(decision, score)`; weekly summary aggregated in SQL (2.2 s on 115k rows today) |
| — | Model behaviour tests (invariance, directional) and a Locust load test (testing strategy) |

### Not started

Database backups and a restore drill ([maintenance.md](docs/maintenance.md)); a second API replica (a crash costs ~13 s of failed requests, game day 6b).

---

<sub>This README is updated as each step is completed. Features are only marked ✅ Done once they are implemented and verified.</sub>
