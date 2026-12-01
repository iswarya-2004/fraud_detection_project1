# Time Split & Leakage Checklist (Step 1.4)

> **Leakage** means the model sees information during training that it would **not** have when making a real prediction. Offline scores then look great and production scores collapse.

---

## 1. The split

| Split | Share | Period | Rows | Fraud rate | Used for |
|---|---|---|---|---|---|
| **train** | oldest 70% | 2019-01-01 → 2020-06-21 | 1,296,675 | 0.579% | Fitting models, fitting encoders and scalers, EDA |
| **valid** | next 15% | 2020-06-21 → 2020-10-03 | 277,859 | 0.439% | Model selection, tuning, **threshold choice** |
| **test** | newest 15% | 2020-10-03 → 2020-12-31 | 277,860 | 0.333% | **One** final, untouched estimate |

- Code: [`src/fraud/data/split.py`](../src/fraud/data/split.py). Run `python -m fraud.data.split`.
- The cut-offs are **timestamps**, so rows with the same timestamp never fall on both sides of a boundary.
- `check_no_time_overlap()` asserts `max(train time) < min(valid time)` and `max(valid time) < min(test time)`. It runs on every split.

### Why not a random split?

With a random split, a card's **later** transactions land in training while its **earlier** ones land in test. The model can then:
- learn a card's future behaviour (for example, a fraud burst that is 80% in train and 20% in test, so the test frauds are trivially "known"), and
- benefit from future trends (for example, seasonal shifts).

That inflates scores. A time split reproduces real deployment: **train on the past, predict the future.** Here, a random split would also hide the falling fraud rate (data card K4), which we must handle when choosing the threshold.

## 2. Leakage checklist

Check every feature against this list before it goes into a model. Phase 2 features will be added to the register below.

| # | Rule | How we enforce it | Status |
|---|---|---|---|
| L1 | **No feature uses the label** (`is_fraud`) or anything derived from it (for example, "card had fraud before" built from labels the system wouldn't have yet) | Pipeline allow-list (`remainder="drop"`); `test_only_allow_listed_columns_reach_the_model` | ✅ Enforced |
| L2 | **No feature uses data after the transaction time.** Rolling and velocity windows end *at* the current transaction | `closed="left"` windows; `test_future_rows_do_not_change_past_features` | ✅ Enforced |
| L3 | **No customer-level statistic is computed on the full dataset.** For example, a card's average amount must use only that card's *earlier* transactions, not all of its transactions | Running total minus current amount; `test_current_transaction_is_excluded` | ✅ Enforced |
| L4 | **Fit preprocessing on train only.** Scalers, encoders, imputers and target encoders are fitted on train and then *applied* to valid and test | `ColumnTransformer` inside a `Pipeline`; `test_scaling_is_learned_from_fit_data_only` | ✅ Enforced (Phase 3 must call `fit` on train only) |
| L5 | **Resampling only on train.** SMOTE and undersampling are never applied to valid or test | `imblearn` pipeline: the sampler runs only in `fit`; `test_resampling_only_happens_during_fit` | ✅ Enforced |
| L6 | **No ID-like columns as features**: `trans_num`, `cc_num`, `unix_time`, row index | Explicit feature allow-list | ✅ Documented in data card |
| L7 | **No peeking at the test set.** EDA, tuning and threshold choice use train and valid only; test is used once at the end | EDA notebook reads `train.parquet` only | ✅ Followed in Step 1.3 |
| L8 | **Time-aware cross-validation.** CV inside train uses forward-chaining folds (`TimeSeriesSplit`), not shuffled K-fold | `training/cv.py` (rejects unsorted data); used for imbalance, feature selection and tuning | ✅ Enforced |
| L9 | **Train/serve parity.** Features are computed by the same code in training and in the API, using only data available at request time | Row features live inside the pipeline (`FeatureBuilder`); history semantics are defined by `add_velocity` | ✅ Enforced: the API runs `add_velocity` itself on the card's stored history; parity measured on 300 real transactions through Postgres (max diff 2e-13) and tested in `test_serving.py` ([api.md §4](api.md)) |

## 3. Known risks specific to this dataset

| Risk | Why | Mitigation |
|---|---|---|
| Fraud bursts straddle a split boundary | A burst can start before a cut-off and end after it | Expected and realistic: the model sees the start, then must catch the rest in the future. Velocity features must still use only past rows |
| Same cardholders in all splits | 908 of 914 test-period cards also appear in train | Fine for a time split, but we cannot claim new-customer performance |
| Fraud rate falls across splits (0.58% → 0.44% → 0.33%) | Drift and seasonality (December) | Choose the threshold on **valid**, not train; report precision and recall at that threshold on test |
| Target-encoding `cc_num` | Each card is defrauded in a single burst (data card K3), so the encoding memorises | Don't use `cc_num` as a feature |

## 4. Feature register

Definitions are in [`features.md`](features.md).

| Feature | Inputs | Uses only past data? | Learned parameters fitted on train only? | Reviewed |
|---|---|---|---|---|
| `hour`, `day_of_week`, `is_night` | timestamp | ✅ current row only | Scaler (linear) | ✅ 2026-12-01 (`day_of_week` dropped in step 2.5) |
| `age` | timestamp, dob | ✅ age at transaction time | Scaler (linear) | ✅ (fairness review in Phase 3) |
| `distance_km` | cardholder and merchant lat/long | ✅ current row only | Scaler (linear) | ✅ (dropped in step 2.5) |
| `amt` / `amt_log` | amt | ✅ current row only | Scaler (linear) | ✅ |
| `category` | category | ✅ current row only | Category list (one-hot / ordinal) | ✅ |
| `txn_count_1h`, `txn_count_24h` | card's earlier timestamps | ✅ window [t − w, t) | Scaler (linear) | ✅ tested (`txn_count_1h` dropped in step 2.5) |
| `amt_sum_24h` | card's earlier amounts | ✅ window [t − 24h, t) | Scaler (linear) | ✅ tested |
| `amt_to_card_mean_ratio` | card's earlier amounts | ✅ previous rows only | Scaler (linear) | ✅ tested |
| `hours_since_prev_txn` | card's previous timestamp | ✅ | Imputation median + scaler (linear) | ✅ tested |
| ~~`cc_num`, `trans_num`, `unix_time`, `merchant`, `gender`, names~~ | — | — | — | ❌ Excluded by the allow-list |
