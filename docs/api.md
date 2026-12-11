# Backend API (Phase 4)

> A FastAPI service that scores a card transaction, returns a decision with its top 5 reasons, stores every prediction in PostgreSQL and accepts delayed fraud labels. It runs **locally** (uvicorn + Postgres in Docker). Containerising the API and deploying it come in Phases 6–7.

## 1. Run it

```powershell
copy .env.example .env               # then replace every "change-me" (see the file)
docker compose up -d db              # PostgreSQL 16, waits until "healthy"
alembic upgrade head                 # create / update the tables (never by hand)
python -m fraud.db.seed              # optional: load 1.85M historical transactions as card history
uvicorn fraud.api.main:create_app --factory --port 8000
```

Open <http://127.0.0.1:8000/docs> for interactive Swagger docs ("Authorize" → paste an API key from `.env`).

> **Windows note:** use `127.0.0.1`, not `localhost`, in `DATABASE_URL`. On Windows, `localhost` tries IPv6 first; Docker listens only on IPv4, so every connection waited about 2 minutes (measured: `alembic current` took 2 min 18 s, then 6 s after the change).

## 2. Endpoints

| Method | Path | Key? | What it does |
|---|---|---|---|
| GET | `/health/live` | no | The process is up. If it fails, restart the container |
| GET | `/health/ready` | no | Model loaded **and** database reachable (503 otherwise). If it fails, stop routing traffic |
| POST | `/v1/predict` | yes | Score one transaction |
| POST | `/v1/predict/batch` | yes | Score 1–1,000 transactions |
| POST | `/v1/feedback/{prediction_id}` | yes | Record the true label (fraud / legit) later |
| GET | `/v1/model` | yes | The serving model version and thresholds |
| GET | `/v1/predictions` | yes | Stored predictions, highest score first; `?decision=review&unlabelled=true` = the review queue (Phase 5) |
| GET | `/v1/monitoring/summary` | yes | Volume, decisions, score histogram, latency, labels for the last `days` (Phase 5) |

### Example: `POST /v1/predict` (a real response from the champion model)

```json
// request (X-API-Key header required)
{"cc_num": "<card>", "trans_time": "2021-01-03T23:40:00", "amount": 955.20,
 "merchant": "Example Store", "category": "shopping_net",
 "lat": 40.0, "long": -75.0, "merch_lat": 40.3, "merch_long": -75.4, "dob": "1978-06-21"}

// response
{"prediction_id": "6345e825-…", "request_id": "c5c6c0b6…",
 "score": 0.821155, "decision": "review", "threshold": 0.404119, "block_threshold": 0.97,
 "model_name": "fraud-detector", "model_version": "1",
 "top_features": [
   {"feature": "amt",                    "value": 955.2,   "contribution": 9.6311},
   {"feature": "is_night",               "value": 1,       "contribution": 1.5893},
   {"feature": "amt_to_card_mean_ratio", "value": 17.101,  "contribution": 1.2148},
   {"feature": "txn_count_24h",          "value": 0,       "contribution": 1.174},
   {"feature": "hours_since_prev_txn",   "value": 77.1344, "contribution": 1.0712}],
 "history_available": true, "latency_ms": 80.89}
```

Reading it: $955 at 23:40, **17× this card's usual amount**. `contribution` is a SHAP value in log-odds; a positive value raises the risk. `score` is a **risk score for ranking, not a probability** (see the model card).

### Errors: always one shape

```json
{"error": {"code": "validation_error", "message": "Invalid request",
           "request_id": "d03408a2…",
           "details": [{"loc": ["body", "amount"], "msg": "Input should be greater than 0", "type": "greater_than"}]}}
```

| Status | When |
|---|---|
| 401 | Missing or wrong `X-API-Key` |
| 404 | Feedback for an unknown prediction |
| 409 | Feedback for a prediction that already has a label |
| 422 | Invalid input: amount ≤ 0, unknown category, time zone on `trans_time`, misspelt field, batch > 1,000, … |
| 500 | Unexpected error. The stack trace goes to the log only; the client gets the request ID |
| 503 | Model not loaded, or the database is down (feedback only) |

Validation errors never echo the rejected values, so a card number can't leak back into a response or a log.

## 3. Decisions: three bands

| Score | Decision | Where the number comes from |
|---|---|---|
| < 0.404 | **approve** | Cost-optimal threshold from Phase 3 (valid set, assumed $10 per false alarm). Stored as a tag on the model version, so it travels with its model |
| 0.404 – 0.97 | **review** | An analyst checks it |
| ≥ 0.97 | **block** | `BLOCK_THRESHOLD`, a **business policy setting**, not a model property |

How 0.97 was chosen (validation set only, test untouched):

| Flag if score ≥ | Flagged | Precision | Recall |
|---|---|---|---|
| 0.404 | 1,530 | 77.4% | 97.0% |
| 0.90 | 1,239 | 92.4% | 93.8% |
| 0.95 | 1,196 | 94.6% | 92.6% |
| **0.97** | **1,158** | **96.7%** | **91.7%** |
| 0.99 | 1,077 | 98.8% | 87.1% |

0.97 is the lowest round value with ≥ 95% precision: about 1 in 30 blocked transactions would be a genuine customer. That leaves 372 transactions for review over the 3.5-month validation window. The 95% bar is **my assumption**; the business must set it.

## 4. Request flow, and the decisions behind it

1. **Auth**: `X-API-Key` checked with `secrets.compare_digest` against every key in `API_KEYS` (constant time; no keys configured = reject everything).
2. **Validation (Pydantic)**:
   - 11–19-digit card numbers. The guide said 12, but **8,819 real dataset transactions use 11-digit numbers**.
   - Naive local `trans_time`: the training data has no time zones, and `hour` / `is_night` depend on local time.
   - One of the 14 known categories.
   - `extra="forbid"`, so a misspelt field is an error.
   - Amount rounded to cents, so the model sees exactly what history will store.
3. **Card hashing**: HMAC-SHA256 with `CARD_HASH_SALT`. A plain SHA-256 of a card number could be reversed by trying every number; without the key it can't. The raw number is never stored or logged.
4. **Velocity query**: the card's last 24 h of transactions, plus **one summary row** (count, sum, latest time) for everything older.
5. **Features**: the **training function itself** (`add_velocity`) runs on that history; the saved pipeline's `FeatureBuilder` does the rest.
6. **Score, decision, SHAP**: preprocessing runs once and feeds both the model and the explainer.
7. **Response**, then a **background task** stores the transaction and prediction. If the database is down, they go to `logs/predictions_fallback.jsonl` (NFR-3).

### Train/serve parity: proven, not assumed (leakage rule L9)

| Check | Result |
|---|---|
| Real data: 300 validation transactions rebuilt through the **real Postgres velocity query**, compared with the training features | Max difference 2×10⁻¹³ (float rounding) on all 5 history features |
| Real data: serving score vs offline `pipeline.predict_proba` | Identical (difference 0) |
| Training path after adding the `prior` option: recompute all 1.85M rows | Identical to the saved processed data |
| Unit test `test_serving_features_match_training_features` | Runs on every commit |

### A model contract check at startup

The saved pipeline insists on the **exact columns it was fitted on**, including `gender` and `city_pop`, which it never uses. Calling it without them crashed. The API can't supply those columns. So at startup it computes which columns the model really reads (the `FeatureBuilder` inputs plus the `ColumnTransformer` allow-list) and refuses to start if any of them is missing. The unused ones are filled with blanks. A future model that started using `gender` would fail loudly at startup instead of silently scoring garbage.

## 5. Database (PostgreSQL, Alembic)

| Table | One row per | Notes |
|---|---|---|
| `transactions` | transaction received (or seeded) | `cc_num_hash`, never the number; `payload` JSONB without the card number |
| `predictions` | scoring call | score, threshold, decision, top features (JSONB), model version, latency, request ID, `history_available` |
| `feedback` | label | UNIQUE per prediction: a label is never silently overwritten (409) |

- **Migrations:** `9995cdcb8fc2` creates the tables. `673015e553e7` replaces the (card, time) index with a **covering index** that also stores `amount`.
- **Checking for drift:** `alembic check` reports "No new upgrade operations detected", meaning the code's tables match the migrations.
- **Planned:** the guide's `monitoring_runs` table arrives with Phase 7 as its own migration.

## 6. Latency (NFR-1: p95 < 100 ms). Honest status: **not met on this laptop**

Measured with `python scripts/latency_check.py --n 300`: sequential requests against the real champion, with 1.85M transactions of history in Postgres, on a Windows laptop.

| Version | Server p50 | Server p95 |
|---|---|---|
| 1. Load the card's full history (median 2,199 rows) | 177 ms | 398 ms |
| 2. Last 24 h + one summary row per card | 135 ms | 256 ms |
| 3. + covering index (summary query 22.5 → 2.0 ms, index-only scan) | 123 ms | 220 ms |

Where the time goes now (per-stage timings from the `scored` log line, 200 requests):

| Stage | p50 | p95 |
|---|---|---|
| History query (2 small queries) | 26 ms | 75 ms |
| History features (`add_velocity`, pandas) | 51 ms | 106 ms |
| Model + SHAP | 44 ms | 94 ms |

The database is no longer the bottleneck: a bare round trip takes about 1 ms. The remaining cost is **Python CPU time**, with large variance on this machine; the same stages run about twice as fast in a standalone script. Next steps, in order of expected gain:

1. **Vectorise `add_velocity`** with NumPy `searchsorted` instead of pandas `groupby().rolling()`: three rolling windows cost about 11 ms of fixed overhead even on 5 rows. It is training code, so the full-data regression check above must stay identical.
2. **Measure on the Phase 6 container** (Linux, dedicated CPU) instead of a busy Windows laptop.
3. If still needed, compute SHAP reasons only for review/block decisions, which would need sign-off because NFR-7 says "every decision explainable".

## 7. Logs and request IDs

One JSON object per line on stdout:

```json
{"ts": "2026-12-01T14:00:35.522+00:00", "level": "INFO", "logger": "fraud.serving.model",
 "message": "model_loaded", "request_id": null, "model_name": "fraud-detector",
 "model_version": "1", "threshold": 0.404119, "block_threshold": 0.97}
```

- **Request IDs:** every request gets an ID, either the client's `X-Request-ID` if it is safe (letters, digits, `._-`, at most 64 characters) or a new one. It appears in the response header, in error bodies, in every log line and in the `predictions` row.
- **Per-request log lines:** an access line (method, path, status, duration) and a `scored` line (decisions, `history_available`, per-stage timings).

## 8. Tests

`pytest` runs 145 tests in about 90 s. The 4 PostgreSQL tests are skipped unless `TEST_DATABASE_URL` points at a separate database:

```powershell
docker compose exec db psql -U fraud -d fraud -c "CREATE DATABASE fraud_test"
$env:TEST_DATABASE_URL = "postgresql+psycopg://fraud:<password>@127.0.0.1:5433/fraud_test"
pytest -m postgres
```

| File | Covers |
|---|---|
| `test_serving.py` | Card hashing, train/serve parity, the 24 h window and the older-history summary, same-second ties, batch ordering, model contract, decision bands, SHAP sign and class |
| `test_api.py` | Health, auth (401), validation (422) without echoing input, batch limits, persistence, card history, database-down fallback (NFR-3), feedback 201/404/409, safe 500, request IDs, JSON logs |
| `test_postgres_integration.py` | Alembic upgrade → schema; predict → row in a **real** Postgres; feedback; velocity query; CHECK constraint; downgrade |
| `test_seed.py` | History seeding, hashing, refusal to seed twice |

**A bug only Postgres caught:** predictions were inserted before their transactions. SQLite ignores foreign keys by default, so every unit test passed; Postgres rejected the insert. The fix flushes transactions first. SQLite in tests now enforces foreign keys too, so the fast tests catch this class of bug.

**Coverage** (`pytest --cov`, with Postgres): **82.1% of `src/`** (NFR-9 target: 80%).
- **API, database and serving modules:** 96–100%.
- **Exception:** `serving/model.py` is at 80%. `load_champion` needs a real MLflow registry; it is exercised by the live runs above, not by unit tests.
- **Uncovered:** the training command-line scripts (`train.py`, `experiments.py`, `tune.py`).

## 9. Known limitations

- **Latency:** NFR-1 is not met locally (section 6).
- **History race:** two transactions for the same card arriving within milliseconds may not see each other, because history is written after the response. This is acceptable at this scale; a real system would use a feature store or a streaming update.
- **Velocity history grows forever.** The summary query stays fast thanks to the covering index; at real scale, `transactions` would be partitioned by month.
- **The fallback file** (`logs/predictions_fallback.jsonl`) is loaded back with `python -m fraud.db.replay_fallback` (Phase 10).
- **API keys are shared secrets with no roles.** JWT and roles are covered in Project 2.
- **Local only:** not containerised or deployed yet (Phases 6–7), so this is not production-ready.

### Bug found in Phase 11: report reads cancelled by the scoring timeout

While taking the dashboard screenshots, the Review Queue and Monitoring pages showed
*"Database unavailable, retry later"* with a healthy database.

**Cause.** The engine gives every query a 200 ms `statement_timeout`. That limit is meant
for the scoring path, so a slow history lookup cannot hold up a payment. The report
endpoints shared it. With 115,025 stored predictions (105 MB, from the Phase 9/10 replays),
the review queue scans the whole `predictions` table (there is no index on `decision`):

- 120 ms in `EXPLAIN ANALYZE`,
- 205–284 ms through the API right after a restart, so Postgres cancelled it.

CI never saw it because its database is almost empty.

**Fix.** `GET /v1/predictions`, `/v1/monitoring/summary` and `/v1/monitoring/reports/latest`
run `SET LOCAL statement_timeout` = `DB_REPORT_TIMEOUT_MS` (default 5000) for their own
transaction only. The scoring path keeps 200 ms.
`test_report_reads_get_a_longer_timeout_than_scoring` (real Postgres) checks three things:

1. `pg_sleep(0.3)` is cancelled on the scoring path.
2. The same query succeeds in a report session.
3. The connection is back at 200 ms afterwards.

After the fix, on the same data:

| Endpoint | Before | After |
|---|---|---|
| Review queue | 503 | 200 in 0.09–0.19 s (1.1 s cold) |
| Weekly summary | 503 | 200 in 2.1–2.2 s |

**Still open.** The summary loads a week of rows into pandas, so its time grows with
traffic. At real volume it should aggregate in SQL. The review queue needs an index on
`(decision, score)` so it does not scan the table.
