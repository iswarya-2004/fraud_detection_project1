# Maintenance routine

What has to happen, and how often, to keep the fraud model useful after it ships.
Each task is marked:

- **Automated**: a workflow or scheduled job does it.
- **Manual**: a person does it, using a tool from this repo.
- **Not built**: needed in production but not built yet.

> This routine assumes the Phase 8 server is live. No public server exists yet, so the
> cron jobs and the deploy workflow below have only been rehearsed on a laptop.

## Daily

| Task | How | Status |
|---|---|---|
| Check firing alerts | Prometheus `:9090/alerts` or the Grafana dashboard; one runbook entry per alert ([runbook.md](runbook.md)) | Manual. Alerts are **not delivered** to anyone yet (no Alertmanager) |
| Error rate and latency | Grafana panels: 5xx share, 422 share, p95 latency | Manual (the panels and alerts exist) |
| Review-queue size | Dashboard → Review Queue page; label the flagged transactions | Manual |
| Fallback file empty? | `FraudPredictionsNotStored` alert; replay with `python -m fraud.db.replay_fallback` | Alert automated, replay manual |
| OS security updates | `unattended-upgrades` on the server ([bootstrap.sh](../deploy/bootstrap.sh)) | Automated (server not created yet) |

## Weekly

| Task | How | Status |
|---|---|---|
| Drift report | `deploy/monitoring-jobs.sh` from cron, Mondays 06:00 ([monitoring.md](monitoring.md)) | Automated by cron on the server; read by a person |
| Labelled performance report | Same job (`performance` report from delayed labels) | Automated; read by a person |
| Shadow comparison | Same job, only if `SHADOW_MODEL_ALIAS` is set ([retraining.md](retraining.md)) | Automated while a challenger is in shadow |
| Triage new failure cases | Look at missed frauds and false alarms in the review queue; add any new pattern to the runbook | Manual |
| Dependency updates | Dependabot opens grouped PRs for pip, Docker base images and GitHub Actions ([dependabot.yml](../.github/dependabot.yml)); CI must be green before merging | PRs automated, merge manual |
| Image vulnerability scan | Trivy in CI on every pull request ([cicd.md](cicd.md)) | Automated |

## Monthly

| Task | How | Status |
|---|---|---|
| Retrain a challenger | `python -m fraud.training.retrain --cutoff <date>`: rolling 12-month window, gate against the champion ([retraining.md](retraining.md)) | Manual. A scheduled trigger is **not built** |
| Decide on promotion | Read the gate report; if it passes, run shadow mode for a week, then `python -m fraud.training.promote promote --version <N> --reason "..."` | Manual on purpose (ADR-09 in [decisions.md](decisions.md)) |
| Rebuild the drift reference after a promotion | Command printed by `promote` | Manual |
| Merge or close Dependabot PRs | Read the changelog for major versions; re-run the quality gate | Manual |
| Test a database backup restore | Restore the latest `pg_dump` into a scratch database and count rows | **Not built.** There are no backups yet ([deployment.md](deployment.md)) |

## Quarterly

| Task | How | Status |
|---|---|---|
| Revisit the threshold | Re-run the cost analysis with the business's current cost of a missed fraud vs a false alarm (`--fp-cost`) | Manual |
| Prune unused features | SHAP importance + drop-one CV, as in step 2.5 ([features.md](features.md)) | Manual |
| Re-read the model card | Remove claims that are no longer true ([model_card.md](model_card.md)) | Manual |
| Re-read the runbook and ADRs | Update entries that the last quarter's incidents proved wrong | Manual |
| Game day | Repeat a few scenarios from the [runbook game day](runbook.md) on a staging copy | Manual |

## What is missing for a real production routine

1. **Alert delivery** (Alertmanager → e-mail or Slack). Without it, every "daily" check
   depends on someone opening Grafana.
2. **Backups and a restore drill.** Losing the server's disk today loses all predictions and labels.
3. **Scheduled retraining**, with labels exported from the `feedback` table.
4. **Branch protection** on `main`, so Dependabot PRs cannot merge without green CI
   ([cicd.md §4](cicd.md#4-one-time-repository-setting-github-web-ui)).
