# Retraining, promotion and rollback (Phase 10)

How a new model version gets from "trained" to "serving", and back out again.

```mermaid
flowchart LR
    T[Trigger<br/>monthly, or FraudRecallLow] --> R[retrain<br/>rolling window]
    R --> G{Gate<br/>same holdout<br/>as champion}
    G -->|fail| K[Keep champion<br/>version tagged gate=fail]
    G -->|pass| S[Shadow mode<br/>scores live traffic,<br/>never acts]
    S --> H{Human review<br/>shadow report}
    H -->|no| K
    H -->|yes| P[promote<br/>champion alias moves]
    P --> M[Monitoring<br/>Phase 9 jobs + alerts]
    M -->|problem| RB[rollback<br/>one command]
```

**Rule: nothing retrains straight into production.** A retrained model is a *challenger*.
It becomes the champion only after it beats the champion on the same data, has run in
shadow mode, and a person runs `promote`.

---

## 1. Retraining (Step 10.1)

```powershell
python -m fraud.training.retrain --cutoff 2020-12-31 --tracking-uri http://127.0.0.1:5000
python -m fraud.training.retrain --cutoff 2020-12-31 --no-register   # report only
```

`--cutoff` is "the last day whose labels are complete". In production that is about 30
days ago, the label delay from [monitoring.md §5](monitoring.md#5-performance-from-delayed-labels-step-93).

**Rolling windows, all ending at the cutoff:**

```
|------- train: 12 months -------|-- threshold: 4 weeks --|-- holdout: 6 weeks --| cutoff
```

| Window | Used for | Why this way |
|---|---|---|
| train (12 months) | Fit the champion's recipe ([`configs/best_params_lgbm.json`](../configs/best_params_lgbm.json)) | Rolling, not "all data ever": fraud patterns change, and a year still covers every season once |
| threshold (4 weeks) | Pick the challenger's cost-optimal threshold (same rule as Phase 3: missed fraud $ + $10 per false alarm) | A threshold chosen on the training data would be too optimistic |
| holdout (6 weeks) | Score **both** models | The most recent labelled weeks. Neither model has seen them. Same rows for both = a fair comparison |

The **recipe** (model type, features, hyper-parameters) stays the same. Retraining
refreshes the model on newer data. Changing the recipe is a code change and goes
through a pull request and the CI quality gate ([cicd.md](cicd.md)).

**Data note.** In this project the "new production data" is the dataset's own test period
(Oct–Dec 2020). That is honest only because v1's final evaluation on it is finished
(Phase 3). From now on, that period is history the next model may learn from, the same
way real production data becomes training data.

## 2. The promotion gate (Step 10.2)

[`configs/promotion.json`](../configs/promotion.json). **Every** rule must pass:

| Rule | Why |
|---|---|
| Lower end of the 90% bootstrap interval of the PR-AUC gain > 0 | "Better on one holdout" can be luck. The challenger must be better in at least ~95% of resamples |
| Expected cost not higher | The business metric, not only a ranking metric |
| Recall at its threshold at most 0.02 below the champion's | Catching fraud is the job. A cheaper model that misses more is not acceptable |
| Flag rate within 0.5×–2× of the champion's | Analyst workload. Doubling the review queue overnight is an operational change that needs a decision, not a model update |

**Why bootstrap whole cards.** Resampling *rows* treats every transaction as independent.
They are not: one card's transactions share a person and their habits. With 378 frauds
in the holdout, resampling rows makes the interval look narrower than it is. The gate
resamples **cards** (all their transactions together) and scores both models on the
same resample ("paired"). Luck that helps both models then cancels out.

### Measured: three rehearsals (2026-12-06, cutoff 2020-12-31)

Same windows each time: train 2019-10-23 → 2020-10-22 (926,706 rows, 4,849 frauds),
threshold 2020-10-23 → 2020-11-19 (63,870 rows, 269 frauds), holdout 2020-11-20 →
2020-12-31 (168,046 rows, 378 frauds). Runtime about 2 minutes on the laptop.

| | Champion | Challenger | PR-AUC gain, 90% CI | Gate |
|---|---|---|---|---|
| **A. Real retrain** vs the real champion v1 ([report](../reports/retrain_2020-12-31.json)) | PR-AUC 0.9686, recall 0.966, precision 0.685, flag rate 0.32%, cost $5,740 | PR-AUC 0.9681, recall 0.968, precision 0.684, flag rate 0.32%, cost $5,784 | −0.0004 [−0.0051, +0.0046]; better in 42% of resamples | ❌ FAIL (gain not proven, cost +$44) |
| **B. Bad challenger**: `amt_sum_24h` removed ([report](../reports/retrain_rehearsal_bad_challenger.json)) | as A | PR-AUC 0.8939, recall 0.968, precision 0.227, flag rate 0.96%, cost $13,167 | −0.0757 [−0.0989, −0.0561] | ❌ FAIL on 3 rules (gain, cost, 3.0× workload) |
| **C. Weak champion** (40 trees, learning rate 0.02), throwaway registry ([report](../reports/retrain_rehearsal_weak_champion.json)) | PR-AUC 0.8028, recall 0.902, precision 0.366, flag rate 0.56%, cost $15,417 | the challenger of A | +0.1656 [+0.1352, +0.2104]; better in 100% | ✅ PASS on all 4 |

What this shows:

- **A is the honest result:** retraining on fresher data did **not** beat the champion.
  This simulated dataset is quite stable over time, so a new model is not automatically
  a better one. The gate kept v1, and `promote` then refused v3 (tag `gate=fail`).
- **B:** the recall rule alone would have let this model through: it picks a low
  threshold and keeps recall. Cost and workload catch it: 3× the alerts at a third of
  the precision.
- **C** exercises the pass path end to end (promote, then rollback) without touching the
  real registry.
- Rerunning A gave identical numbers (deterministic LightGBM training, fixed bootstrap seed).

## 3. Promote and rollback

```powershell
python -m fraud.training.promote status   --tracking-uri http://127.0.0.1:5000
python -m fraud.training.promote promote  --version 3 --reason "beat v1 on 2020-12 holdout, shadow ok"
python -m fraud.training.promote rollback --reason "recall alert after promotion"
docker compose restart api        # the API reads the alias at startup
```

Only **aliases** move. Model versions are never deleted:

| Alias | Points at |
|---|---|
| `champion` | what the API serves |
| `previous` | the champion before the last promotion: `rollback` swaps the two |
| `challenger` | the latest retrained candidate (removed when it is promoted) |

- **Audit trail in the registry.** Each move tags the versions involved with `*_at`,
  `*_by` and `*_reason`, for example `promoted_reason` on the new champion.
- **Refusals.** `promote` refuses a version whose gate failed or was never run. `--force`
  overrides this (for example an urgent hotfix model) and stores `[FORCED]` with the reason.
- **Rollback is two-way.** Running it twice undoes it.
- **No silent swap.** A running API keeps its model until it restarts. Afterwards, check
  `GET /v1/model` or the `fraud_model_info` metric. Measured: start → ready in 18.6 s on the dev
  stack (2 workers; each loads the model and builds its SHAP explainer).
- **Last three versions.** The spec asks to "keep the last three versions for instant
  rollback". `rollback` reaches one step back. Older versions are still in the registry,
  and `promote --version N --force --reason ...` reaches them.

## 4. Shadow mode

```powershell
# .env (or the server's .env): score every request with the challenger too
SHADOW_MODEL_ALIAS=challenger
docker compose up -d api
# a week later:
docker compose run --rm api python -m fraud.monitoring.jobs shadow
```

- **When it scores.** The shadow model scores the **same feature frame** as the champion,
  in a background task **after** the response is sent and **before** the rows are stored.
  Its score and decision go into the same `predictions` row (`shadow_model_version`,
  `shadow_score`, `shadow_decision`).
- **What the caller sees.** Nothing changes for the caller. The response, the latency and
  the decision all come from the champion.
- **Failure handling.** A failure never costs a prediction:
  - If the shadow model cannot load, the API serves without it and logs
    `shadow_model_load_failed`.
  - If it fails to score, the rows are stored without shadow values and
    `fraud_shadow_failures_total` counts the failure.
- **Live metrics.** `fraud_shadow_model_info{model_version}` shows which model is in shadow.
  `fraud_shadow_predictions_total{decision}` sits next to `fraud_predictions_total`, so
  Grafana shows the challenger's would-be flag rate from the first minute.
- **No SHAP for shadow.** Nobody acts on a shadow decision, so it gets no explanation,
  which keeps the extra CPU small.

**The shadow report** (`kind="shadow"` in `monitoring_reports`, also at
`GET /v1/monitoring/reports/latest?kind=shadow`) answers two questions separately:

1. *How differently would it act?* Needs no labels, so it is known from day one:
   decision agreement, both flag rates and their ratio, rank correlation of the scores,
   and how many transactions only one of the two models would flag.
2. *Would it be more right?* Needs **mature** labels (30 days) and the same label rules as
   the performance job. Its recommendation is advice only: `promote` is still a human step.

**Honest limit.** Labels exist where the *champion's* decisions created them (analysts
review what the champion flags). A fraud only the challenger would flag is still found:
it was approved, then charged back. But a transaction only the champion flagged, and
nobody labelled, is unknown for *both*. The recall comparison is fair; the precision
comparison rests on the "approved + no chargeback = legitimate" assumption.

**Migration** `b7e2c4a91f30` is expand-only: three nullable columns and a wider check
constraint (`kind` may now be `shadow`). The Phase 9 image runs unchanged against it.

### Measured: shadow rehearsal (2026-12-06)

Champion v1 served, challenger v3 (the real retrain of §2, gate failed) in shadow mode.
Traffic: 47,522 real test-period transactions, 2020-11-23 → 12-06, replayed in time
order (`scripts/replay_traffic.py`, shifted to 2021-02-22 → 03-07). Both weeks lie inside
v3's holdout, so neither model was trained on them. Labels arrived as in production:
analysts labelled 90% of flagged rows, and every approved fraud came back as a
chargeback. The report ran with `--now 2021-04-08`, when both weeks were mature.

| | Champion v1 | Shadow v3 |
|---|---|---|
| Flag rate (live, no labels needed) | 0.42% | 0.43% (ratio 1.01) |
| Decision agreement | 99.88% (20 only-champion flags, 22 only-shadow flags) | |
| Score rank correlation (Spearman) | 0.83 | |
| Recall on 141 confirmed frauds | 0.9645 | 0.9645 |
| Precision | 0.764 | 0.747 |
| PR-AUC | 0.9736 | 0.9731 |
| **Report verdict** | | **do not promote** (`pr_auc_not_worse` failed) |

- **The live comparison agrees with the offline gate.** Both say v3 is not better than v1,
  so the decision is the same twice, from independent data.
- **Why 141 frauds and not 160.** The 10% of flagged frauds that analysts did not label
  count as unknown. That is the label rule working as designed.
- **The shadow check is strict.** It compares raw PR-AUC with no bootstrap, so a 0.0005
  difference already blocks. That is on purpose: the shadow report only confirms. The
  statistical test is the offline gate.

**Cost of shadow mode** (same load, 5 requests/s for 120 s, single requests):

| | Shadow on | Shadow off |
|---|---|---|
| Client p50 / p95 | 113 / 127 ms | 114 / 132 ms |
| API container memory | ~610 MiB | ~560–573 MiB |

No measurable latency cost, because the shadow scores after the response is sent. It
costs about 40–50 MiB of memory: a second model in each of the 2 workers.

## 5. What is automated, what is not

| Step | Status |
|---|---|
| Retrain + gate + register as `challenger` | Implemented, one command (`fraud.training.retrain`) |
| Promote / rollback | Implemented, one command each, human-triggered by design |
| Shadow scoring + weekly shadow report | Implemented; the server's weekly `monitoring-jobs.sh` runs the shadow job while `SHADOW_MODEL_ALIAS` is set |
| **Scheduled** monthly retraining | **Not implemented.** Planned: a monthly job that runs `retrain` and opens a pull request or issue with the report. It needs the labelled data where the job runs. Here that data lives on the laptop (Kaggle download + Phase 2 pipeline), not on the server |
| Retraining triggered by `FraudRecallLow` | **Manual**: the runbook says to run `retrain`. Automatic triggering would need the same data access as the schedule |
| Automatic promotion | **Never**, on purpose |
