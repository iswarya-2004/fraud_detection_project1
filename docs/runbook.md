# Runbook (Step 9.4)

What to do when an alert fires. One section per alert in
[`monitoring/prometheus/alerts.yml`](../monitoring/prometheus/alerts.yml); each alert's
`runbook` annotation links here. How the monitoring works: [monitoring.md](monitoring.md).

> **Status:** written and checked against a local rehearsal (docs/monitoring.md, §6), not
> yet used in a real incident. Alerts are **not delivered** to anyone yet (no
> Alertmanager): look at Prometheus → *Alerts* or the Grafana dashboard. Update this page
> after every real incident: what happened, what worked, what was missing.

## Before you start

**Where to look**

| | Development (laptop) | Server (SSH tunnel first, see below) |
|---|---|---|
| Firing alerts | http://127.0.0.1:9090/alerts | same, through the tunnel |
| Grafana dashboard | http://127.0.0.1:3000 (user `admin`) | same, through the tunnel |
| Dashboard (reports) | http://127.0.0.1:8501 → Monitoring | `https://<your domain>` → Monitoring |

Server tunnel (from the laptop, PowerShell):

```powershell
ssh -L 9090:127.0.0.1:9090 -L 3000:127.0.0.1:3000 deploy@<server>
```

**Commands.** On the server, from `/srv/fraud-detection`, every `docker compose` below means:

```bash
dc() { IMAGE_TAG=$(cat .deployed_sha) docker compose -f docker-compose.prod.yml "$@"; }
```

On the laptop it is plain `docker compose` in the project folder.

**Severity.** `critical`: customers are affected now, act immediately. `warning`: look
within a working day.

**First three questions, for every alert:** Did we just deploy (`cat .deployed_sha
.previous_sha`, GitHub → Actions)? Is it one component or everything (`dc ps`)? Since
when (Grafana: widen the time range)?

---

## Service alerts

### FraudApiDown

**Means:** Prometheus has not reached the API's `/metrics` for 2 minutes. **Impact:**
critical. No scoring, or Prometheus lost its way to the API (then scoring may still work).

1. `dc ps api`. Is it running, restarting, or `unhealthy`?
2. `dc logs --tail 100 api`. Look for a crash at start-up (bad migration, missing env
   variable) or `OOMKilled` (`docker inspect <container> --format '{{.State.OOMKilled}}'`).
3. From outside: `curl -s https://<domain>/health/live`. If this works, the API is fine
   and the problem is Prometheus → API (`dc logs prometheus`).

**Fix:** container stopped → `dc up -d api`. Crash right after a deploy → roll back:
`bash deploy.sh rollback`. Out of memory → check `mem_limit` in
`docker-compose.prod.yml` against `docker stats`.

### FraudModelNotLoaded

**Means:** the API process runs but has no model. `/health/ready` returns 503, and so
does every scoring request. **Impact:** critical.

1. `dc logs api | grep model_load_failed` shows the reason.
2. Usual causes: MLflow down (`dc ps mlflow`), the registry has no `champion` alias (new
   empty volume), or the model version lacks the `threshold` tag.

**Fix:** MLflow down → `dc up -d mlflow`, then `dc restart api` (the model loads only at
start-up). Empty registry → publish the model again through the SSH tunnel
([deployment.md](deployment.md), first start), then `dc restart api`.

### FraudApiErrorRate

**Means:** more than 1% of `/v1` requests failed with 5xx for 5 minutes. **Impact:**
critical. Clients get errors.

1. Grafana → *5xx responses / s by route*. Which route?
2. `dc logs api | grep '"level": "ERROR"'`. Every error line has a `request_id`; one
   grep shows that request's whole story.
3. 503 on `/v1/predictions` or `/v1/monitoring/*`: these read endpoints share the API's
   200 ms database time limit. One timeout was seen on a cold start in the rehearsal
   (monitoring.md, §7). Check the database (`dc ps db`, `dc logs db | grep -i error`).

**Fix:** started with a deploy → `bash deploy.sh rollback`. Database problems → see
[FraudScoringWithoutHistory](#fraudscoringwithouthistory).

### FraudPredictLatencyHigh

**Means:** p95 latency of `/v1/predict` has been above 100 ms (NFR-1) for 10 minutes, with
real traffic. **Impact:** warning. Slower answers. A caller with a short timeout may
start failing.

**Known:** this system does **not** meet NFR-1 today (p95 ≈ 125 ms in containers). In the
rehearsal the alert fired under steady single-request load (monitoring.md, §6). Until
the velocity code is made faster, this alert describes a known gap. It is not an
incident by itself.

1. Grafana → *p95 time per scoring stage*: `history_query` (database), `features`
   (pandas velocity code) or `model_and_shap`?
2. `docker stats`: is a container at its CPU or memory limit?
3. More traffic than usual (*Requests / s by route*)?

**Fix:** database stage → check the velocity index exists
(`\d transactions` in `psql` shows `ix_transactions_card_time_amount`). CPU-bound → more
`API_WORKERS` only helps if the server has spare cores.

### FraudScoringWithoutHistory

**Means:** the card-history query is failing, so transactions are scored as brand-new
cards. **Impact:** warning, but serious for quality. The API keeps answering (NFR-3),
but without velocity features, the model's strongest signals. Expect missed frauds and
odd scores.

1. `dc ps db`, `dc logs --tail 50 db`.
2. `dc logs api | grep history_unavailable` shows the error type (e.g. `OperationalError`
   = cannot connect or statement timeout).

**Fix:** database down → `dc up -d db`. Statement timeouts under load → look for long
queries: `dc exec db psql -U fraud -d fraud -c "select pid, now()-query_start, query from
pg_stat_activity where state <> 'idle'"`.

### FraudPredictionsNotStored

**Means:** predictions could not be written to the database and went to the fallback file
`/app/logs/predictions_fallback.jsonl` (volume `apilogs`). **Impact:** warning.
Customers are fine. But the review queue, labels and monitoring reports miss these
transactions until they are restored.

1. Same database checks as above.
2. Size of the gap: `dc exec api wc -l /app/logs/predictions_fallback.jsonl`.

**Fix:** fix the database first. Then load the file back into the database. No replay
script exists yet; this is a known gap (monitoring.md, §7). Keep the file until it has
been loaded.

---

## Model alerts (from the weekly jobs)

### FraudDataDrift

**Means:** in the latest drift report, more than 30% of the model's features have a
different distribution than the reference (the validation period). **Impact:** warning.
**Drift is not proof of a worse model.**

**Known:** the backtest on real data shows this alert fires **every week** of the test
period. The cause is three card-activity features that move with seasonal volume
(`txn_count_24h`, `amt_sum_24h`, `hours_since_prev_txn`), while weekly recall stayed at
0.92–1.00 (monitoring.md, §4). Expect this alert in normal operation until the rule is
refined.

1. Dashboard → Monitoring → *Data drift*: **which** features? Seasonal activity features
   alone are the known pattern. `amt`, `category`, `hour` or `age` moving is new.
2. Did the input change? A new client, a changed field format (amounts in cents?), a
   new merchant category.
3. Did the scores change (score statistic, flag rate)? Data drift without score drift
   rarely matters.
4. Check the latest **performance** report (below). That is the evidence.

**Fix:** input bug → fix the client or validation. Real-world change with worse
performance → retraining (Phase 10). Real-world change with stable performance → note it
here and keep watching.

### FraudFlagRateDoubled

**Means:** the share of transactions flagged (review + block) at least doubled compared
with the previous window. **Impact:** warning. Twice the analyst workload, and possibly
twice the blocked customers.

1. Did the model version change (Grafana *Model version serving*, report
   `current_model_versions`)?
2. Which features drifted in the same report? Larger amounts push scores up.
3. Is it a real fraud attack? Ask the analysts what the new flags look like (review
   queue).

**Fix:** a new model → compare with the previous version, roll back (move the `champion`
alias back, Phase 10). An attack → the model is doing its job, warn the review team.

### FraudRecallLow

**Means:** in the latest mature week (labels complete) with at least 20 confirmed
frauds, the model caught under 70% of them. **Impact:** critical. Fraud is getting
through.

1. Dashboard → Monitoring → *Model performance*: one week or a trend?
2. Coverage: with low *flagged label coverage*, recall is understated. Unlabelled
   flagged frauds count as unknown. Ask the analysts to finish the queue, then rerun the
   job.
3. Which frauds were missed? Labelled `chargeback` = approved but fraud:
   `select t.category, t.amount, p.score from feedback f join predictions p on
   p.id=f.prediction_id join transactions t on t.id=p.transaction_id where f.source =
   'chargeback' and f.is_fraud order by t.trans_time desc limit 50;`
4. Same week's drift report: did a feature move?

**Fix:** a new fraud pattern → retrain with the new labels (Phase 10). Short-term, a
lower review threshold catches more, at the cost of more false alarms (a business
decision: the threshold is a model-version tag).

### FraudMonitoringReportMissing

Also used by **FraudMonitoringReportStale**.

**Means:** no drift report exists, or the newest is older than 8 days. The weekly jobs
are not running. **Impact:** warning. The model alerts above are blind until fixed.

1. Server: `crontab -l` (as `deploy`). Is the weekly line there?
2. `tail -50 /srv/fraud-detection/monitoring-jobs.log`.
3. Run it by hand: `bash monitoring-jobs.sh`.

**Fix:** common errors: no `reference/reference.parquet` (build it and copy it,
monitoring.md §5); `insufficient_data` (fewer than 1,000 transactions in the window, so
there is nothing to judge, which is not an error).
