# Monitoring (Phase 9)

How we know the service and the model are still healthy after deployment. What to do when
an alert fires: [runbook.md](runbook.md).

> **Status:** built and rehearsed on the laptop's Docker stack with replayed real
> traffic (§6). Not running on a server yet (no server exists, Phase 8). Alerts are
> evaluated and shown, but **not delivered** to anyone (no Alertmanager yet).

```mermaid
flowchart LR
    C[Clients] --> API
    subgraph live [Live: every request]
        API -- "/metrics (every 15 s)" --> P[(Prometheus<br/>15 days)]
        P --> G[Grafana dashboard]
        P --> A[Alert rules<br/>alerts.yml]
    end
    API -- "stores score + features" --> DB[(PostgreSQL)]
    L[Analysts + chargebacks] -- "labels, weeks later" --> DB
    subgraph batch [Batch: weekly jobs]
        J[fraud.monitoring.jobs] -- reads --> DB
        R[(reference.parquet<br/>validation period)] --> J
        J -- "monitoring_reports" --> DB
    end
    DB -- "latest reports as gauges" --> API
    DB --> D[Streamlit dashboard<br/>Monitoring page]
```

Two speeds, one alerting system:

| | Live (Step 9.1) | Batch, weekly (Steps 9.2-9.3) |
|---|---|---|
| Question | Is the **service** healthy right now? | Is the **model** still right? |
| Signals | latency, errors, traffic, decisions, scores, degraded scoring | data drift, prediction drift, precision/recall from labels |
| Delay | seconds | a week (drift) to a month+ (labels must arrive) |
| Code | `src/fraud/api/metrics.py` | `src/fraud/monitoring/{drift,performance,jobs}.py` |

The batch results are stored in the `monitoring_reports` table. The API turns the
latest report of each kind into Prometheus gauges, so **one** set of alert rules covers
both.

---

## 1. Run it

```powershell
docker compose up -d                       # now also starts Prometheus and Grafana
python -m fraud.monitoring.reference       # once per champion model (~20 s)
python -m fraud.monitoring.jobs all        # the weekly jobs (drift + performance)
```

| What | Where |
|---|---|
| Grafana dashboard *Fraud detection: service and model* | http://127.0.0.1:3000 (user `admin`, password = `GRAFANA_ADMIN_PASSWORD` in `.env`) |
| Prometheus: firing alerts | http://127.0.0.1:9090/alerts |
| Raw metrics | http://127.0.0.1:8000/metrics |
| Reports for analysts | Streamlit → Monitoring → *Weekly reports* |
| Latest report as JSON | `GET /v1/monitoring/reports/latest?kind=drift` (API key) |

`.env` needs `GRAFANA_ADMIN_PASSWORD` (see `.env.example`).

## 2. Service metrics (Step 9.1)

| Metric | Type | Labels | Used for |
|---|---|---|---|
| `fraud_http_request_duration_seconds` | histogram | method, route, status | latency percentiles, request rate, 5xx share |
| `fraud_predictions_total` | counter | decision, model_version | traffic, decisions, live flag rate |
| `fraud_prediction_score` | histogram | | score distribution |
| `fraud_scoring_stage_seconds` | histogram | stage | which stage got slow |
| `fraud_history_unavailable_total` | counter | | scored without card history (degraded) |
| `fraud_persist_failures_total` | counter | | predictions sent to the fallback file |
| `fraud_model_loaded`, `fraud_model_info` | gauge | model_version | is a model serving, which one |
| `fraud_drift_*`, `fraud_flag_rate*`, `fraud_performance_*`, `fraud_monitoring_report_timestamp_seconds` | gauge | | latest weekly reports |

Design points worth knowing in an interview:

- **Route templates, not paths.** The `route` label is `/v1/feedback/{prediction_id}`,
  never the real ID. Every distinct label value is a new time series. IDs in labels grow
  Prometheus' memory without limit ("cardinality explosion"). Unknown paths share
  `unmatched`.
- **Several worker processes.** uvicorn runs 2 workers (`API_WORKERS`). Each process
  counts only its own requests, and a scrape reaches one random worker. In the container
  `PROMETHEUS_MULTIPROC_DIR` makes each worker write its numbers to files, and `/metrics`
  sums them. Verified: two workers wrote files (`counter_24.db`, `counter_25.db`), and
  the smoke test's request count matched across workers.
- **Histograms, not averages.** p95 is computed in Prometheus from bucket counts
  (`histogram_quantile`). Bucket edges are dense around the 100 ms target, so the
  estimate near the target is precise.
- **`/metrics` has no API key** (like `/health`). It holds counts and timings only, and
  on the server Caddy does not route it to the internet.

## 3. Drift (Step 9.2)

**Reference.** `python -m fraud.monitoring.reference` samples **50,000 rows of the
validation period** (2020-06-21 to 2020-10-03) with the champion's feature values and
scores. Validation, not training data: the model's scores on its own training rows are
too optimistic to serve as "normal". The file stores the model version it belongs to.
The job warns if a different version is serving.

**Current data.** Since Phase 9 every prediction stores the model's feature values as
served (`predictions.features`, JSONB). The drift job compares exactly what the model
saw, computed by the serving code, not a re-computation.

**Statistics** (`src/fraud/monitoring/drift.py`), per feature the model uses (9 for
champion v1):

| Feature type | Statistic | Drifted when |
|---|---|---|
| numeric | Wasserstein distance ÷ reference standard deviation | > 0.1 |
| categorical | Jensen-Shannon distance (base 2, 0 to 1) | > 0.1 |

- **Dataset drift:** more than 30% of features drifted (the project guide's rule).
- **Prediction drift:** the same numeric statistic on the scores, plus the flag rate
  (share ≥ review threshold). The flag rate is compared with the reference and with the
  previous window; alert when it doubles.
- **Windows** use the transaction time (event time), 7 days by default. Below **1,000
  transactions** the job reports `insufficient_data` instead of judging (§4, noise).

**Why not Evidently?** The guide suggests Evidently. Its newest release (0.7.23,
including pre-releases on 2026-12-06) needs `plotly<6` (we pin 7.2.0), and it does
**not import at all** with our pandas 3.1.1. It uses a private pandas function that no
longer exists:
`ImportError: cannot import name 'infer_dtype_from_object' from 'pandas.core.dtypes.common'`.
Downgrading pandas would mean re-verifying train/serve parity for the whole project.
Evidently's data-drift preset uses the same two distances with the same 0.1 thresholds
by default for large samples, so this implementation (about 100 lines, scipy only)
follows that method. Exact values may differ slightly (e.g. the logarithm base). It
also keeps ~39 extra packages out of the API image. Revisit when Evidently supports
pandas 3.

## 4. Does the drift check work? Backtest on real data

`python scripts/drift_backtest.py` → [`reports/drift_backtest.json`](../reports/drift_backtest.json)
(83 s). Same code as the weekly job, champion v1, the reference above.

**Noise: how often does unchanged data look drifted?** Random windows of held-out
validation rows (same period as the reference), 50 windows per size:

| Window size | ≥ 1 feature "drifted" | Dataset-drift alert |
|---|---|---|
| 200 | 92% | 48% |
| 500 | 30% | 2% |
| **1,000** | 8% | **0%** |
| 5,000 | 0% | 0% |
| 20,000 | 0% | 0% |

Small windows are noise. Hence the minimum of 1,000 rows. A week here has ~16,000-32,000
transactions. With only 50 windows per size, "0%" means "0 of 50", not "never".

**Backtest: the 14 weeks of the test period (Oct-Dec 2020), never used for training or
tuning.**

| | Result |
|---|---|
| Weeks with a dataset-drift alert | **14 of 14** |
| Features drifted | always the same 3: `txn_count_24h` (statistic 0.21-1.15), `amt_sum_24h` (0.10-0.53), `hours_since_prev_txn` (0.12-0.32) |
| `amt`, `category`, `hour`, `age` | never (all ≤ 0.04) |
| Score statistic | 0.002-0.09 (never above 0.1) |
| Flag rate vs previous week | 0.45-1.36 (never doubled) |
| **Recall at the threshold, true labels** | **0.92-1.00** every week with fraud (alert line: 0.70) |
| PR-AUC per week | 0.93-1.00 |

**The finding.** The three drifting features count card activity, and card activity is
seasonal. Reference (summer): median 4 transactions per card in 24 h. September-October:
3. Mid-December: 6 (Christmas, about twice the weekly volume). The drift is **real**.
**It did not hurt the model**: recall stayed at 0.92 or higher in every week. With 9
features, three activity features moving together cross the 30% rule on their own.

What this means for operations:

- The guide's 30%-rule alert would **fire every week**. It is kept as `severity: warning`
  and the runbook says: check performance first. Drift never triggers a page or an
  automatic retrain.
- The thresholds were **not** tuned on these weeks. That would tune the monitoring to
  the test set. Better rules (per-feature thresholds, a seasonal reference, grouping
  the correlated activity features) are a Phase 10 decision, made on validation data.

**Sensitivity: injected changes** on one real test week (week of 2020-11-09):

| Injected change | Features drifted | Score statistic | Flag rate |
|---|---|---|---|
| none | the 3 seasonal ones | 0.019 | 0.43% |
| amounts × 1.2 | + `amt` | 0.011 | 0.63% |
| amounts × 1.5 | + `amt` | **0.180** | **1.86%** |
| 30% of transactions moved to 23:00 | + `hour`, `is_night` | 0.013 | 0.60% |
| 30% relabelled `shopping_net` | + `category` | 0.022 | 0.41% |

Each change is caught on the feature it touched. (These changes alter only the request
fields, not the card history: in reality larger amounts would also raise `amt_sum_24h`.)

## 5. Performance from delayed labels (Step 9.3)

`src/fraud/monitoring/performance.py`, weekly by transaction time. Rules:

1. A week is judged only when it is **mature**: 30 days after it ended (ASSUMPTION:
   most chargebacks arrive within that time, `--label-delay-days`). Before that: `pending`.
2. In a mature week, an **approved** transaction without a label counts as
   **legitimate**: had it been fraud, a chargeback would have arrived.
3. A **flagged** transaction without a label is **unknown** and left out. A blocked
   payment never gets a chargeback, so "no label" proves nothing.
4. Weeks with fewer than **20 confirmed frauds** are not judged (`too_few_frauds`).
   With 3 frauds, recall jumps by 33 points per fraud.

Consequences: recall = caught ÷ (caught + chargebacks). Frauds hidden among unlabelled
flagged transactions are invisible, so measured recall is a **lower bound** when the
analysts' label coverage is below 100%. Precision is measured on labelled flagged
transactions only. Alert: recall < 0.70.

**Running the jobs on the server.** `deploy/monitoring-jobs.sh` runs both jobs in a
one-off container of the deployed API image. Steps:

1. Build the reference on the laptop (`python -m fraud.monitoring.reference`).
2. Copy it to the server:
   `scp data/reference/reference.parquet deploy@<server>:/srv/fraud-detection/reference/`
3. Add the weekly cron line given in the script's header.
4. Grafana and Prometheus are reached with the SSH tunnel in [runbook.md](runbook.md).
   They are never public.

## 6. End-to-end rehearsal (laptop, 2026-12-06)

The full stack in Docker (6 services healthy), champion v1. `scripts/replay_traffic.py`
replayed **every** transaction of three test-period weeks through the API at the real
fraud rate, moved 13 weeks later. Labels were posted the production way: analysts
labelled 90% of flagged transactions, and every approved fraud came back as a
chargeback. The jobs then ran with `--now` set to the matching date.

| Check | Result |
|---|---|
| Smoke test with Prometheus check | 10/10 (`prometheus scrapes api`) |
| Replay, 2 normal weeks | 31,900 transactions (216 frauds), 83/s in 20-transaction batches |
| Live recall vs offline backtest, same weeks | 0.930 / 0.974 live vs 0.930 / 0.966 offline |
| Drift job on served features vs offline backtest (week 2) | same 3 features drifted; score statistic 0.0377 vs 0.0369; flag rate 0.83% vs 0.826% |
| Performance job vs independent SQL (same rules) | identical: recall 0.9205 / 0.9727, precision 0.7864 / 0.8629 |
| Same SQL, replay rows only, vs replay ground truth | identical: recall 0.9186 / 0.9720, precision 0.7822 / 0.8595 (job numbers differ by 54 older demo rows in those weeks) |
| Measured recall vs true recall | 0.919 vs 0.930: lower bound, as designed (10% of flags unlabelled) |
| Injected week, amounts × 1.5 | 5/9 features drifted (`amt`, `amt_to_card_mean_ratio` added), score statistic 0.247, flag rate 0.83% → 2.32% (×2.65). Analyst precision fell to 17% |
| Alerts in Prometheus after the jobs | `FraudDataDrift` and `FraudFlagRateDoubled` firing; `FraudMonitoringReportMissing` resolved; no `FraudRecallLow` (recall 0.97) |
| Latency alert under steady single requests | 13 min, 8,322 requests (10.7/s), all 200: `FraudPredictLatencyHigh` **fired**. Client-measured p95 109 ms (p50 91 ms). Prometheus estimated 123 ms: `histogram_quantile` interpolates inside the 100-125 ms bucket, so near a bucket edge it is an estimate, not a measurement. p95 per stage: features 49 ms, model + SHAP 49 ms, history query 24 ms |
| Alert rule unit tests (`promtool test rules`) | 10 test groups pass; deliberately broken expectations fail |
| Grafana | dashboard provisioned from Git, data source healthy, all 22 panel queries valid |
| Jobs runtime | ~13 s each (including `ANALYZE`) |
| API image size | 708.6 MiB, unchanged (Phase 6: 708 MB) |

**Found by the monitoring itself (first replay attempt, 500-transaction batches):** see §7.1.

## 7. Known issues and limitations

### 7.1 Batch scoring loses card history (bug since Phase 4, found in this phase)

The first replay sent batches of 500. **All 31,900 transactions** were scored **without**
card history, and 4,000 predictions went to the fallback file instead of the database.
The API still answered 200 every time. Monitoring caught it:
`fraud_history_unavailable_total` = 31,900, and the alerts `FraudScoringWithoutHistory`
and `FraudPredictionsNotStored` **fired**. (Those rows were deleted and the replay was
repeated with 20-transaction batches.)

Cause: the API gives every database statement **200 ms** (sized for one prediction).
The "older history" part of the velocity query aggregates ~2,000 rows per card:

| Cards in one request | Query time |
|---|---|
| 1 | 3 ms |
| 20 | 34 ms |
| 100 | 145 ms |
| 500 | 442 ms |

So `/v1/predict/batch` (up to 1,000 transactions) **silently degrades above ~130 cards**.
Even 20-card batches lost history twice in 1,595 calls (40 transactions, 0.13%). Not
fixed in this phase. Options for later: a per-card running summary table (count, sum,
last time) updated on insert, which makes the query independent of history length; or
a statement timeout that scales with batch size.

### 7.2 Other limitations

| Limitation | Effect |
|---|---|
| Alerts are not delivered | Somebody must look at Prometheus/Grafana. Next step: Alertmanager → e-mail or Slack, with `critical` paging and `warning` creating tickets |
| Drift alert fires on seasonality (§4) | Expect it weekly; the runbook says check performance first |
| 200 ms limit also applies to read endpoints | One cold-start `/v1/predictions` call timed out (503) in the rehearsal; a burst of these would trigger `FraudApiErrorRate` |
| Statistics go stale for new data | Fixed for the jobs (`ANALYZE` first; without it the drift query hit the 120 s limit). The API's own queries use indexes and were not affected |
| Label-maturity assumption (30 days) | An ASSUMPTION; real chargeback windows can be longer. Recall is a lower bound when analysts skip flags |
| Reference tied to one model version | Rebuild after every promotion. Phase 10: `promote`/`rollback` print the rebuild command; not automatic, because the data needed lives on the laptop, not the server |
| ~~No fallback-file replay tool~~ | Fixed in Phase 10: `python -m fraud.db.replay_fallback` (runbook, FraudPredictionsNotStored) |
| Multiprocess gauges | `livemin`/`livemax` gauges can keep a dead worker's value until the container restarts (prometheus_client limitation) |
| Prometheus keeps 15 days | Longer history needs remote storage |
| Smoke test's "label visible" check | It looks for its prediction among the top 500 by score in that decision. After the replays (~56,000 approved predictions in the dev database) a low-scoring test prediction is not in that list, so the check fails on the dev stack (9/10). On a fresh database (CI) it passes. Fix: a `GET /v1/predictions/{id}` endpoint |
| History race (Phase 10 skew check) | A card's transaction is stored by a background task AFTER the response. A next transaction of the same card arriving before that insert commits does not see it (1 of 25,833 replayed rows, at 750x real speed). Rapid bursts (card testing) are where it would matter. Fix options: insert the transaction before responding (+ a few ms), or a per-card in-memory/Redis cache |
| Retraining ignores the `feedback` table | `fraud.training.retrain` learns from the dataset's labels. New chargebacks (game day scenario 2) would not reach the next model until a label export from `feedback` exists |
| Grafana/Prometheus memory on the server | +640 MB of limits (384 + 256); check the VM has room before adding |
