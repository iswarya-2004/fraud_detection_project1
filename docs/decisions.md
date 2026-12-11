# Architecture decision records

Why the system is built the way it is. One record per decision: the situation, what was
decided, what was rejected, and what it costs. All are **accepted** unless marked otherwise.
They were written down at the end of the project (Phase 11), from the phase docs where
each decision was made and measured.

Format: *Context* (the problem), *Decision*, *Alternatives* (and why not), *Consequences*
(what we pay, what to watch).

---

### ADR-01: Split data by time, never randomly (Phase 1)

- **Context:** the model always scores future transactions. Card features look at a
  card's history.
- **Decision:** train = up to 2020-06-21, validation up to 2020-10-03, test up to
  2020-12-31. Features are computed on the full timeline, each row from its own past only.
- **Alternatives:** a random stratified split puts a card's later transactions into
  training, so the results look better than production will ever be.
- **Consequences:** the test period includes Christmas, which training never saw. That
  is more realistic and slightly harsher. → [leakage_checklist.md](leakage_checklist.md)

### ADR-02: PR-AUC to compare models, expected cost to pick the threshold (Phase 3)

- **Context:** 0.44–0.58% fraud. Accuracy and ROC-AUC look excellent even for weak
  models (logistic regression: ROC-AUC 0.968, PR-AUC 0.546).
- **Decision:** rank models by PR-AUC. Choose the threshold that minimises missed-fraud
  dollars plus $10 per false alarm on validation (0.404). Report test once.
- **Alternatives:** threshold 0.5 (no business meaning); maximising F1 (treats a $5 and a
  $2,000 miss alike).
- **Consequences:** the $10 is an **assumption**. If the business cost differs, the
  threshold must be recomputed (it is a model-version tag, not code).
  → [modeling.md](modeling.md)

### ADR-03: One feature implementation for training and serving (Phases 2 and 4)

- **Context:** the strongest signals are per-card velocity features. Two
  implementations (pandas offline, SQL online) would drift apart unnoticed.
- **Decision:** the API loads the card's recent history and summary from PostgreSQL and
  runs the **training** function (`add_velocity`) on it.
- **Alternatives:** compute the features in SQL (faster, but a second implementation); a
  feature store (right at scale, too heavy here).
- **Consequences:** parity is proven (2×10⁻¹³ on 300 real transactions). The cost is
  latency: pandas per request is part of why p95 is 125 ms (target 100 ms).
  → [api.md](api.md)

### ADR-04: Class weights for imbalance (Phase 3)

- **Context:** each fraud is outnumbered ~170:1.
- **Decision:** `class_weight="balanced"` in LightGBM.
- **Alternatives:**

  | Method | CV PR-AUC |
  |---|---|
  | Class weights (chosen) | 0.9746 ± 0.009 |
  | Undersampling | 0.9667 ± 0.013 |
  | SMOTE | 0.8349 ± 0.162 (unstable) |
- **Consequences:** scores are **not calibrated** (a score of 0.6 means about 11% fraud).
  The API calls it a risk score, and calibration is listed as future work.
  → [modeling.md](modeling.md)

### ADR-05: Explanations in every response (Phases 3–5)

- **Context:** analysts must justify a block. Customers dispute decisions.
- **Decision:** top-5 SHAP contributions, the base value and log-odds in every
  prediction; a waterfall chart in the dashboard.
- **Alternatives:** global feature importance only (says nothing about *this*
  transaction); explain on demand (one more round trip, and the stored reasons would
  be lost).
- **Consequences:** SHAP is part of the ~45 ms model step. At scale: explain flagged
  transactions only.

### ADR-06: Store predictions after responding, with a file fallback (Phase 4)

- **Context:** NFR-3: scoring must continue when the database is down. Latency matters.
- **Decision:** a background task inserts after the response. If the insert fails, the
  rows go to a JSON-lines file. `fraud.db.replay_fallback` loads it back (Phase 10).
- **Alternatives:** insert before responding (simple, consistent, slower, and fails with
  the DB); a message queue (the right tool at scale, one more service here).
- **Consequences:** the **history race**. A card's next transaction can miss the previous
  one if it arrives within the insert delay (skew check: 1 in 25,833). Open item.

### ADR-07: Database circuit breaker (Phase 10 game day)

- **Context:** game day 5 stopped PostgreSQL. Every request still answered, but after
  ~4 s of connection attempts.
- **Decision:** after a connection failure, skip the database for 5 s per worker. A
  statement timeout (one slow card) does **not** open it.
- **Alternatives:** shorter connect timeouts only (still paid on every request).
- **Consequences:** p50 86 ms during the same outage. One probe request per cooldown is
  still slow (p95 ~4 s). → [runbook.md](runbook.md#game-day-step-103-2026-12-06-and-2026-12-10)

### ADR-08: Model loaded once at start-up from the registry alias, with background retry (Phases 4, 10)

- **Context:** loading per request is far too slow. The registry can be down at
  start-up.
- **Decision:** load `fraud-detector@champion` at start-up. If that fails, start without
  a model (live = OK, ready = 503) and retry every 30 s. MLflow client retries are set to
  fail fast.
- **Alternatives:** crash and let Docker restart (a restart loop while the registry is
  down); bake the model into the image (a model change would need a new deploy).
- **Consequences:** a promotion needs an API restart (~19 s on the dev stack). No silent
  model swap.

### ADR-09: Champion/challenger with a card-level bootstrap gate; promotion stays human (Phase 10)

- **Context:** a retrained model is not automatically better. One holdout can be lucky.
  Rows of one card are not independent.
- **Decision:** both models on the same 6-week holdout. The challenger passes only if all
  of these hold:
  - the lower end of the 90% card-bootstrap interval of the PR-AUC gain is above 0;
  - cost is not higher;
  - recall is at most 0.02 lower;
  - the flag rate stays within 0.5×–2×.

  Then shadow mode, then a person runs `promote`.
- **Alternatives:** "new PR-AUC > old PR-AUC" (noise decides); automatic promotion (no
  one checks the context, such as a holiday or a policy change).
- **Consequences:** the first real retrain was rejected (gain −0.0004), correctly.
  Retraining is not scheduled yet. → [retraining.md](retraining.md)

### ADR-10: Drift alerts are warnings; recall is the critical alert (Phase 9)

- **Context:** the drift backtest fired in 14 of 14 test weeks (seasonal card activity),
  while recall stayed 0.92–1.00.
- **Decision:** drift → warning plus "check performance first". Recall below 0.70 on a
  mature week → critical. Drift never triggers a retrain on its own.
- **Alternatives:** retrain on drift (it would retrain every week for nothing); tune the
  thresholds on the test weeks (that tunes monitoring to the test set).
- **Consequences:** recall alerts arrive late (labels mature after 30 days). Drift is the
  early, noisy signal.

### ADR-11: Drift statistics with scipy instead of Evidently (Phase 9)

- **Context:** the guide suggests Evidently. Version 0.7.23 does not import with pandas
  3.1.1, and it needs `plotly<6`.
- **Decision:** the same default methods, Wasserstein (numeric) and Jensen-Shannon
  (categorical), implemented with scipy, with unit tests.
- **Alternatives:** pin pandas back (it holds every other library back); Evidently in a
  separate environment (one more image to keep up to date).
- **Consequences:** no HTML reports out of the box. The dashboard and Grafana show the
  results instead.

### ADR-12: One server with Docker Compose and Caddy (Phase 8)

- **Context:** a portfolio project with a free-tier budget.
- **Decision:** a single Ubuntu VM. Caddy is the only public service (automatic HTTPS,
  1 MB body limit, password on the dashboard). Images are deployed by Git SHA, with
  automatic rollback.
- **Alternatives:** Kubernetes (scheduling and replicas this load does not need);
  managed PaaS (less to learn about Linux, networking and TLS).
- **Consequences:** no high availability. A crash costs ~13 s of failed requests (game
  day 6b). No backups yet. → [deployment.md](deployment.md)
