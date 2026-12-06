# Analyst dashboard (Phase 5)

> A Streamlit app for fraud analysts with four pages: Home, plus the guide's three (score a transaction and see why, work the review queue, watch the service). It runs **locally** and reaches data **only through the API**. Containers come in Phase 6.

## 1. Run it

```powershell
docker compose up -d db                                   # Postgres (Phase 4)
uvicorn fraud.api.main:create_app --factory --port 8000   # the API, terminal 1
streamlit run src/fraud/dashboard/Home.py                 # the dashboard, terminal 2
python scripts/simulate_traffic.py --n 400                # optional demo traffic, terminal 3
```

Open <http://localhost:8501>. The dashboard reads `API_URL` and `DASHBOARD_API_KEY` from `.env` (see `.env.example`).

## 2. Architecture: the dashboard only talks to the API

```text
Browser ──> Streamlit (fraud.dashboard) ──HTTP + X-API-Key──> FastAPI ──> PostgreSQL
                                                              (model, rules, data)
```

- **No database access.** All of the API's rules, such as validation and never returning card numbers, therefore also protect the dashboard. The API can also change its storage without breaking the UI.
- **Its own key.** `DASHBOARD_API_KEY` is one of the API's `API_KEYS`, so the dashboard's access can be revoked without breaking other clients.
- **One client module.** `fraud/dashboard/client.py` is the only place that makes HTTP calls. It turns error responses into `ApiError` (status, code, message, request ID, field details), which the pages explain in plain words.

New API endpoints for the dashboard (API key required):

| Endpoint | Returns |
|---|---|
| `GET /v1/predictions?decision=review&unlabelled=true&limit=50` | The review queue, highest score first. Each item carries amount, category, merchant, time, top reasons and label, **never the card number** |
| `GET /v1/monitoring/summary?days=7` | Volume, decisions, review/block rates, score histogram (20 bins), latency p50/p95/p99 per window and per day, label counts, drift (`null` until Phase 7) |
| `POST /v1/predict` (extended) | Now also `base_value` and `log_odds`, which the waterfall needs |

## 3. The pages

| Page | What an analyst does | Built on |
|---|---|---|
| **Home** | Sees whether the API is ready, which model version is serving, and the thresholds | `/health/ready`, `/v1/model` |
| **1 · Score** | Enters a transaction, gets a score gauge (green/amber/red bands), the decision, and a **SHAP waterfall** | `/v1/predict` |
| **2 · Review queue** | Works through flagged, unlabelled transactions, highest risk first; clicks **🚩 Fraud** or **✅ Legit** | `/v1/predictions`, `/v1/feedback/{id}` |
| **3 · Monitoring** | Volume by decision per day, score distribution (log scale, threshold lines), p95 latency against the 100 ms target, label counts, drift placeholder | `/v1/monitoring/summary` |

### How to read the SHAP waterfall

The chart starts at the model's **average output** (base value) and adds one bar per feature: red raises the risk, blue lowers it. It ends at **this transaction's output**. Values are in log-odds, the model's internal scale, and the axis title converts the start and end into scores.

The API returns only the top 5 features. A sixth bar, "all other features", carries the remainder. SHAP is additive (base + all contributions = output), so the chart always ends exactly at the real score. Two tests check this: LightGBM's raw output matches within 10⁻⁶, and the dashboard's bars add up to the API's `log_odds`.

## 4. Live check (real champion model, Postgres with 1.85M rows of history)

Demo traffic: `simulate_traffic.py --n 400` replays test-split transactions moved 92 days later. **Frauds are oversampled to 10%**, against a real rate of 0.33%, so the queue isn't empty. These numbers describe the demo, not real-world model performance.

| Decision | Truly fraud | Truly legit |
|---|---|---|
| approve | 3 | 359 |
| review | 10 | 1 |
| block | 27 | 0 |

15 of the 38 flagged predictions then received their true label as "chargebacks"; 23 stayed in the queues.

Each page was then run headless against the live API with the dashboard's own key:

| Page | Result |
|---|---|
| Home | Ready, `fraud-detector v1`, review ≥ 0.404, block ≥ 0.97 |
| Score | Default example: score 0.995 → block; waterfall from base −12.17 to +5.39 log-odds |
| Review queue | Items listed, highest score first |
| Monitoring | 401 predictions; review rate 2.74%; block rate 6.98%; **p95 latency 133 ms**, above the 100 ms target, as found in Phase 4 |

**An observation to investigate, not a conclusion.** The default example on the Score page is a card number with no history: $912 at 23:41. It scores 0.995 (block), and "hours since previous transaction" (none) is among its top reasons. Brand-new cards are rare in training (999 first transactions), so the model's behaviour on them deserves its own check before anyone trusts it. This is the cold-start limitation in the [model card](model_card.md).

## 5. Tests

`tests/test_dashboard.py` has 14 tests. Pages run headless with Streamlit's `AppTest`, wired to the real FastAPI app (tiny model, SQLite), so each page test goes through page → client → API → database.

| Area | Checked |
|---|---|
| Client ↔ API contract | Score, list, label, double label → 409 with request ID, monitoring, readiness; rejected key → 401; unreachable API; readiness 503 treated as an answer |
| Charts | Waterfall ends exactly at `log_odds`; analyst-facing feature labels; every figure builds |
| Pages | Home metrics; Score scores and explains; a bad card number shows **which field** is wrong; clicking 🚩 Fraud removes the item from the queue; Monitoring with data and when empty; every page explains an unreachable API |

`tests/test_reports.py` has 14 tests: queue filtering and order, labelling removes an item, no card number in responses, query validation, auth, summary numbers, and empty windows.

Whole suite: **174 passed** with Postgres. Coverage of `src/` is **85%**.

## 6. Known limitations

- **No user accounts.** Anyone who can open the dashboard can label transactions, and labels record the source ("analyst") but not *who*. Login and roles are taught in Project 2.
- **Labels can't be corrected** (409 on a second label). That keeps the audit trail simple, but a real tool needs a reviewed correction flow.
- **Monitoring aggregates in Python** over the window's rows. That's fine at this scale; real volume would use SQL aggregation or a metrics system (Phase 7).
- **"Daily" means the day the prediction was made (UTC)**, not the transaction's own time. All demo traffic therefore falls on one day.
- **No drift report yet** (Evidently, Phase 7). The page says so instead of showing an empty chart.
- **Local only**, not containerised or deployed (Phases 6–7), so it is not production-ready.
