# The project in interview form (Step 10.4)

Short answers to the questions interviewers ask about an ML system, with **measured
numbers only**. Each number links to where it was measured. Where something is not done,
it says so. An interviewer who checks the repository should find exactly this.

---

## 1. Resume bullets

Pick one or two; every number is in this repository.

- Built an end-to-end card-fraud detection system (LightGBM, FastAPI, PostgreSQL,
  MLflow, Docker, GitHub Actions) on 1.85M transactions with a 0.52% fraud rate. Test
  PR-AUC 0.970, with 96.1% of fraud caught at 74.8% precision, using a threshold chosen
  from a cost model instead of 0.5.
- Made training and serving share one feature implementation, with
  point-in-time card-velocity features (max difference 2×10⁻¹³ on 300 real transactions). Added a CI
  model-quality gate that catches feature and hyper-parameter regressions in 57 s.
- Ran a 10-scenario failure game day. It found and fixed a database-outage latency
  problem (p50 3.9 s → 86 ms with a circuit breaker) and an API that stayed model-less
  until a manual restart. It also found a training/serving race, by comparing served and
  offline features for 31,900 replayed transactions.
- Built champion/challenger retraining: a rolling window, a card-level paired bootstrap
  gate, shadow mode on live traffic, and alias-based promotion and rollback. It correctly
  rejected a retrained model that was not better (PR-AUC gain −0.0004, 90% CI −0.005 to
  +0.005).

## 2. The 60-second story

Card fraud is rare (0.52%) and costly both ways: a missed fraud costs its amount, a false
alarm costs analyst time and an annoyed customer. I framed it as ranking transactions by
risk, measured with PR-AUC, and chose the threshold that minimises expected cost. Missed
fraud dollars plus an **assumed** $10 per false alarm gave 0.404. The strongest signals
are card-velocity features ("how much has this card spent in the last 24 hours?"). They
must use only the past, and they must be computed the same way in training and in the API.
The API runs the training function itself on the card's stored history. The model is
LightGBM with class weights, tuned with time-series cross-validation. It serves a score,
a decision (approve / review / block) and the top 5 SHAP reasons. Around it: CI/CD with a
model-quality gate, a deploy script with automatic rollback, Prometheus/Grafana with
drift and delayed-label performance jobs, and a retraining flow where nothing reaches
production without beating the champion on the same holdout.

## 3. Numbers to know

| What | Value | Source |
|---|---|---|
| Data | 1,852,394 synthetic transactions (Sparkov), 0.52% fraud, time-based split | [data_card.md](data_card.md) |
| Test PR-AUC / ROC-AUC | 0.9705 / 0.9995 | [final_metrics.json](../reports/final_metrics.json) |
| At threshold 0.404 (test) | recall 96.1%, precision 74.8%, 1,187 alerts for 924 frauds | same |
| Recall at 0.5% false-positive rate (test) | 98.6% | same |
| Train/serve feature parity | max difference 2×10⁻¹³ (300 real transactions, through PostgreSQL) | [api.md](api.md) |
| Latency, container, server-side | p50 87 ms, p95 125 ms. **Target p95 < 100 ms not met** | [containers.md §6](containers.md#6-measured-numbers) |
| CI model gate | 25% card sample, PR-AUC 0.9623 ± 0.01, 57 s; caught 0.854 and 0.861 regressions | [cicd.md §2](cicd.md#2-the-model-quality-gate-step-72) |
| Deploy | bad version rolled back automatically in 43 s (local rehearsal) | [deployment.md](deployment.md) |
| Drift backtest | drift alert in 14/14 test weeks (seasonal activity) while weekly recall stayed 0.92–1.00 | [monitoring.md §4](monitoring.md) |
| Retrain vs champion | 0.9681 vs 0.9686 PR-AUC on 168,046-row holdout, gate failed (correctly) | [retraining.md §2](retraining.md#2-the-promotion-gate-step-102) |
| Shadow mode | 99.88% decision agreement on 47,522 transactions; no measurable latency cost; +40–50 MiB | [retraining.md §4](retraining.md#4-shadow-mode) |
| Game day | 10 scenarios, 5 fixes, 2 documented findings | [runbook.md](runbook.md#game-day-step-103-2026-12-06-and-2026-12-10) |

## 4. Design decisions (short ADRs)

Each one: the decision, the alternative, and why.

| # | Decision | Rejected alternative | Why |
|---|---|---|---|
| 1 | Split by **time** (train → valid → test) | Random split | A random split leaks the future (a card's later habits) into training and overstates results |
| 2 | **PR-AUC** + cost-based threshold | Accuracy, threshold 0.5 | 99.5% accuracy by approving everything; 0.5 has no business meaning |
| 3 | Velocity features computed by **the same function** in training and serving | Re-implement them in SQL for the API | Two implementations drift apart silently (skew); parity is then tested, not hoped for |
| 4 | Class **weights** | SMOTE / undersampling | Same or better CV PR-AUC, no synthetic rows, simpler pipeline ([modeling.md](modeling.md)) |
| 5 | Score + decision + **SHAP reasons** in every response | Score only | Analysts must justify a block; reasons also expose nonsense models |
| 6 | Predictions stored in a **background task**, file fallback | Insert before responding | Latency, and the API keeps scoring when the DB is down (NFR-3). Cost: the history race (§6) |
| 7 | **Alias-based** promotion (`champion`, `previous`, `challenger`) | Deploy a new image per model | Rollback is one command plus a restart; the registry holds the audit trail |
| 8 | **Card-level paired bootstrap** in the gate | "New PR-AUC > old PR-AUC" | One holdout can be lucky; rows of one card are not independent |
| 9 | Promotion stays **human** | Auto-promote if the gate passes | The gate checks numbers, not context (a holiday, a policy change). The cost of a wrong model is high |
| 10 | Drift is a **warning**, recall is **critical** | Retrain on drift | The backtest showed drift every week without any loss of recall: drift ≠ decay |
| 11 | scipy drift statistics | Evidently | Evidently 0.7.23 does not import with pandas 3.1.1; the same default methods in ~40 lines |
| 12 | Circuit breaker for the database | Only timeouts | Game day: with timeouts alone, a DB outage made every request take ~4 s |

## 5. Questions you will get, with short answers

**"How do you know your features have no leakage?"** Rolling windows end *before* the
current transaction (`closed="left"`). The split is by time. A unit test builds a
timeline by hand and checks that no current or future row is counted
([leakage_checklist.md](leakage_checklist.md)).

**"How do you monitor a model when labels arrive 30+ days late?"** Two layers:
- *Now*, without labels: data drift, prediction drift and flag rate.
- *Later*, with labels: weekly recall and precision, but only for **mature** weeks.
  Approved and never charged back counts as legitimate. Flagged but never labelled is
  unknown, so recall is a lower bound.

The job's numbers matched an independent SQL calculation exactly.

**"When do you retrain?"** Monthly, or when the recall alert fires. Never just because of
drift. The challenger must beat the champion on the **same** recent holdout, by a margin
the bootstrap can trust, without raising cost, losing recall or doubling the analyst
queue. Then shadow mode, then a person promotes. A real retrain here did *not* win, and
the system kept the old model. That is the system working.

**"What happens if the database goes down?"** The API keeps scoring. Each transaction is
scored as a new card (weaker), and readiness reports 503 so operators see it. Predictions
go to a fallback file that a replay tool loads back later, safely re-runnable. A circuit
breaker keeps latency normal during the outage. All of this was measured in a game day.

**"What would you do differently at real scale?"**
- A streaming feature store or per-card cache instead of a history query per request
  (also removes the race).
- Two or more API replicas.
- Managed PostgreSQL with backups.
- Alertmanager delivering alerts.
- Labels exported from the feedback table into retraining.
- Calibrated scores.

## 6. Weaknesses to state before they are found

- **Synthetic data** (Sparkov): patterns are cleaner than real fraud. Results will look
  better than in a bank.
- **Latency target not met**: p95 125 ms vs 100 ms in the container. The next step is
  vectorising the velocity function.
- **Scores are not calibrated**: a 0.6 is not "60% fraud". The API calls it a risk score.
- **The $10 false-alarm cost is an assumption.** The threshold moves if it changes.
- **Not live.** The deployment was rehearsed locally; no public server exists yet. Alerts
  are not delivered to anyone.
- **History race.** A card's next transaction can miss the previous one if both arrive
  within the background-insert delay (found by the skew check, 1 in 25,833 replayed rows).
- **Retraining** reads dataset labels, not the feedback table, and it is not scheduled.
- **Batch scoring** loses card history above ~130 cards per request (found in Phase 9,
  documented, not fixed).
