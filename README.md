# Intelligent Fraud Detection & Risk Prediction System

A production-oriented machine learning project that **scores card transactions for fraud risk**, explains each score, and is designed to be monitored and retrained as fraud patterns change.

> **Project status: Phase 2 (Preprocessing & features) complete, except step 2.5, which moves to Phase 3.**
> Data pipeline, EDA, time-based split, cleaning, point-in-time features and the scikit-learn feature pipeline are done. No model has been trained yet. Every feature below is marked as either ✅ **Done** or 🔜 **Planned**. See [Project Status](#10-project-status).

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
| O5 | Train and compare models against a simple baseline using imbalance-aware metrics | 🔜 Planned |
| O6 | Choose an operating threshold based on business costs or a false-positive budget | 🔜 Planned |
| O7 | Explain individual predictions (top contributing features) | 🔜 Planned |
| O8 | Serve predictions through an API with logging, tests, and containers | 🔜 Planned |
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
| Imbalance & boosting | imbalanced-learn, XGBoost, LightGBM | 🔜 Planned |
| Tuning & tracking | Optuna, MLflow | 🔜 Planned |
| Explainability | SHAP | 🔜 Planned |
| Serving & storage | FastAPI, Pydantic, PostgreSQL, SQLAlchemy, Alembic | 🔜 Planned |
| Dashboard | Streamlit | 🔜 Planned |
| Monitoring | Evidently (Prometheus/Grafana optional) | 🔜 Planned |
| Delivery | Docker, Docker Compose, GitHub Actions | 🔜 Planned |

---

## 5. Project Structure

### Current structure (actual)

```text
fraud-detection/
├── configs/                  # YAML configuration (empty placeholder for now)
├── data/                     # NOT committed; only the .gitkeep placeholders are tracked
│   ├── raw/                  # fraudTrain.csv, fraudTest.csv: never modified
│   ├── interim/              # train/valid/test.parquet (time-based split)
│   ├── processed/            # cleaned splits + point-in-time history features
│   └── reference/            # reference data for drift monitoring (later)
├── docs/
│   ├── problem.md            # Problem framing: business goal, ML task, metrics, constraints
│   ├── data_card.md          # Source, licence, SHA-256, stats, known biases, splits
│   ├── eda.md                # EDA questions answered + feature ideas
│   ├── features.md           # Cleaning decisions, feature dictionary, signal check, pipeline
│   ├── leakage_checklist.md  # Why split by time + leakage rules + feature register
│   └── figures/              # Charts generated by the EDA notebook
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
├── tests/
│   ├── conftest.py           # Tiny synthetic fixture (tests never touch real data)
│   ├── test_smoke.py         # Package installs and imports
│   ├── test_load.py          # Checksum verification
│   ├── test_validate.py      # Schema validation catches each kind of bad data
│   ├── test_split.py         # Time ordering, no overlap, no rows lost
│   ├── test_clean.py         # Cleaning decisions
│   ├── test_velocity.py      # Hand-built timeline: no current row, no future rows
│   ├── test_build.py         # Row feature values and edge cases
│   └── test_pipeline.py      # Allow-list, fit-on-train-only, unseen categories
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
| `docs/` | Problem framing, and later the data card, model card, architecture notes and runbook | ✅ `problem.md` exists |
| `configs/` | YAML configuration: paths, features, model parameters, thresholds | ✅ Folder created (config file planned) |
| `data/` | Raw, interim and processed data. **Never committed to Git** | ✅ Folders created and git-ignored |
| `notebooks/` | EDA and experiments only | ✅ `01_eda.ipynb` |
| `src/fraud/` | Installable package root | ✅ Created |
| `src/fraud/data/` | Load, validate and time-split data | ✅ Done |
| `src/fraud/features/` | Feature engineering shared by training and serving | ✅ Done |
| `src/fraud/training/` | Train, tune, evaluate and register models | 🔜 Planned |
| `src/fraud/explain/` | Per-prediction explanations | 🔜 Planned |
| `src/fraud/api/` | Prediction API | 🔜 Planned |
| `src/fraud/monitoring/` | Drift and performance reports | 🔜 Planned |
| `tests/` | Unit, integration and end-to-end tests | ✅ Created (smoke test only) |
| `pyproject.toml` | Package metadata, plus Ruff and pytest configuration | ✅ Done |
| `requirements.txt` / `requirements-dev.txt` | Pinned runtime and development dependencies | ✅ Done |
| `.pre-commit-config.yaml` | Pre-commit hook definitions (Ruff, etc.) | ✅ Done |
| `.gitignore` | Keeps data, virtual environments and secrets out of Git | ✅ Done |
| `.env.example` | Documents required environment variables (real `.env` is never committed) | 🔜 Planned |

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

> Stages 1–3 are **implemented** (Phases 1–2). Stages 4–7 are **planned**. Feature details are in [`docs/features.md`](docs/features.md).

```mermaid
flowchart LR
    A[Data collection] --> B[Validation & time-based split]
    B --> C[Preprocessing & feature engineering]
    C --> D[Model training & tuning]
    D --> E[Evaluation & threshold selection]
    E --> F[Prediction: score + decision + reasons]
    F --> G[Monitoring & feedback labels]
    G -->|retrain| D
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

> 📌 **No results are reported yet.** The project guide sets quality targets for the final test set. These will be checked against a baseline once models are trained, and real results will be added here only after they are measured.

---

## 9. Future Improvements

These go beyond the current scope or will be added in later phases.

| Improvement | Description |
|---|---|
| **Explainability** | Per-prediction SHAP explanations and reason codes for analysts and customer disputes |
| **API deployment** | A containerised FastAPI service with input validation, authentication and health checks |
| **Monitoring** | Scheduled drift reports, latency and error metrics, and alerts when performance drops |
| **Model retraining** | Retrain on newly labelled data and promote a new model only if it beats the current one |
| **Experiment tracking** | Log every training run and version models in a registry |
| **CI/CD** | Automated linting, tests and a model quality gate on every pull request |
| **Analyst dashboard** | A UI to score transactions, view explanations and work a review queue |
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
| — | Project README (this file) |

### 🔜 Next up

| Step | Deliverable |
|---|---|
| 0.2 | Verify remaining tools: VS Code, Docker Desktop (Python and Git verified) |
| 0.3 | Practise the GitHub branch and pull-request workflow (repo is connected) |
| 3.1–3.2 | MLflow tracking and baselines (dummy classifier, logistic regression) |
| 2.5 | Feature selection (moved here: needs the trained models from step 3.3) |

### Not started

Model training, evaluation, explainability, API, database, dashboard, monitoring, and deployment.

---

<sub>This README is updated as each step is completed. Features are only marked ✅ Done once they are implemented and verified.</sub>
