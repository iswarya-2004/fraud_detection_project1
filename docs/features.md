# Preprocessing & Features (Phase 2)

> Steps **2.1–2.4**: cleaning, row-level features, point-in-time velocity features, and the scikit-learn feature pipeline.
> Step **2.5 (feature selection)** needs trained models (importance, SHAP), so it moves to **Phase 3, after step 3.3**.
> All numbers below come from the **train split only** (`python -m fraud.features.make_dataset`, 2026-12-01).

---

## 1. How the pieces fit together

```mermaid
flowchart LR
    A[data/interim/*.parquet<br/>time split] --> B[clean<br/>2.1]
    B --> C[add_velocity<br/>2.3: per-card history,<br/>past rows only]
    C --> D[data/processed/*.parquet]
    D --> E[FeatureBuilder<br/>2.2: stateless row features]
    E --> F[ColumnTransformer<br/>2.4: impute / scale / encode<br/>FIT ON TRAIN ONLY]
    F --> G[model<br/>Phase 3]
```

| Stage | Code | Learns from data? | Where it runs |
|---|---|---|---|
| Cleaning | [`data/clean.py`](../src/fraud/data/clean.py) | No | Offline (dataset build) and API input handling |
| History features | [`features/velocity.py`](../src/fraud/features/velocity.py) | No (each row uses its own card's past) | Offline on the full timeline; in the API from the card's stored history |
| Row features | [`features/build.py`](../src/fraud/features/build.py) `FeatureBuilder` | No (stateless) | **Inside** the model pipeline, the same code in training and serving |
| Preprocessing | [`features/pipeline.py`](../src/fraud/features/pipeline.py) | **Yes**: medians, means/stds, category list | Inside the model pipeline, `fit` on train only |

Rebuild everything:

```powershell
python -m fraud.data.split              # Phase 1: interim time split
python -m fraud.features.make_dataset   # Phase 2: clean + history features + signal report
```

---

## 2. Step 2.1: Cleaning

| Check | What we found | Decision |
|---|---|---|
| **Types** | Timestamp and `dob` are text in the CSV | Parse both to datetime (explicit formats, so a bad value fails) |
| **Duplicates** | 0 duplicate `trans_num` (Phase 1 validation) | Drop duplicates anyway, defensively, so a future data refresh can't double-count |
| **Missing values** | 0 nulls | Fail loudly if any appear. Don't silently impute raw data |
| **Outliers** | Amounts up to $28,948.90 | **Keep.** Large purchases are real events, not errors. Linear models use `log1p(amt)`; trees don't care about scale |
| **Unusable columns** | `unix_time` is shifted ~7 years (data card K5) | Drop |
| **PII-type columns** | `first`, `last`, `street`, `city`, `zip`, `job`, `state` | Drop. `gender` is kept for **fairness analysis only** and is never a model input |
| **Generator artefact** | Every merchant starts with `fraud_` (K6) | Strip the prefix so it can't be mistaken for a label signal |

---

## 3. Feature dictionary

| Feature | Type | Definition | Point-in-time? | EDA evidence |
|---|---|---|---|---|
| `hour` | row | Hour of the transaction (0–23) | ✅ uses only the current row | Q3 |
| `day_of_week` | row | Mon = 0 … Sun = 6 | ✅ | Q3 (weak) |
| `is_night` | row | 1 if 22:00–03:59 | ✅ | Q3: about 85% of fraud |
| `age` | row | (transaction time − dob) / 365.25 | ✅ age *at transaction*, not today | Q4 |
| `distance_km` | row | Haversine distance, cardholder ↔ merchant | ✅ | New |
| `amt_log` | row | `log1p(amt)` (linear models) | ✅ | Q2 |
| `amt` | row | Raw amount (tree models) | ✅ | Q2 |
| `category` | row | Merchant category: one-hot (linear) or ordinal (trees) | ✅ | Q1 |
| `txn_count_1h` | history | Card's transactions in [t − 1h, t) | ✅ `closed="left"` excludes current | Q6 |
| `txn_count_24h` | history | Card's transactions in [t − 24h, t) | ✅ | Q6 |
| `amt_sum_24h` | history | Card's total spend in [t − 24h, t) | ✅ | Q6 *(added: the guide asks for rolling "counts/sums")* |
| `amt_to_card_mean_ratio` | history | amt ÷ mean of the card's **previous** amounts (1.0 for the first transaction) | ✅ running total minus current amount | Q2 + Q5 |
| `hours_since_prev_txn` | history | Hours since the card's previous transaction (NaN for the first) | ✅ | Q6 *(added: EDA's top velocity idea)* |

---

## 4. Signal check (train only)

Each feature is scored **on its own** with PR-AUC, in whichever direction works better. A random score gets PR-AUC = fraud rate = **0.0058**. *Lift* = PR-AUC ÷ 0.0058.

| Feature | Median legit | Median fraud | PR-AUC | Lift |
|---|---|---|---|---|
| `amt_sum_24h` | 171.14 | 1,674.16 | **0.228** | 39× |
| `amt_log` | 3.88 | 5.99 | **0.187** | 32× |
| `amt_to_card_mean_ratio` | 0.66 | 5.16 | **0.136** | 24× |
| `txn_count_1h` | 0 | 0 | 0.020 | 3.5× |
| `is_night` | 0 | 1 | 0.019 | 3.2× |
| `hour` | 14 | 22 | 0.018 | 3.0× |
| `hours_since_prev_txn` | 4.62 | 1.36 | 0.014 | 2.4× |
| `age` | 43.96 | 47.80 | 0.007 | 1.2× |
| `txn_count_24h` | 3 | 4 | 0.007 | 1.1× |
| `distance_km` | 78.23 | 77.93 | 0.006 | **1.0× (no signal)** |
| `day_of_week` | 3 | 3 | 0.006 | **1.0× (no signal)** |

**How to read this:**
- **Amount-based history features are the strongest.** Spend in the last 24 h is a stronger signal than amount alone, because fraud bursts are *high-value* bursts.
- **`hour` looks weaker than it is.** This check rewards *one-directional* relationships ("higher = riskier"), but fraud peaks at both 23:00 and 01:00, either side of midnight. `is_night` and tree models capture that.
- **Low-PR-AUC features can still help in combination.** For example, a burst at night is more suspicious than either signal alone. The real test is model performance in Phase 3.
- **`distance_km` and `day_of_week` show no signal.** The median distance is about 78 km for both fraud and legit, which suggests the simulator places merchants the same way for both. They're kept for now and are the first candidates to drop in step 2.5, with evidence from model importance, not this table alone.
- **This is a sanity check, not feature selection.** Choosing features on univariate scores ignores interactions.

> **Outcome of step 2.5** (done in Phase 3, see [`modeling.md`](modeling.md) §5): `txn_count_1h`, `distance_km` and `day_of_week` were **dropped** after a CV ablation showed no loss. `txn_count_24h`, weak here (1.1×), turned out to be the model's 2nd most important feature through interactions. They're still computed (so the pipeline can re-test them later) but excluded via the `drop` list in `configs/best_params_lgbm.json`.

---

## 5. Step 2.4: The pipeline (fit on train, apply everywhere)

```python
from fraud.features.pipeline import build_feature_pipeline

pipe = build_feature_pipeline("linear")  # or "tree"
pipe.fit(train_df)  # learns medians, means/stds, categories: TRAIN ONLY
X_valid = pipe.transform(valid_df)  # applies the identical transformation
```

| | `linear` (logistic regression, …) | `tree` (random forest, XGBoost, LightGBM) |
|---|---|---|
| Heavy-tailed numerics (`amt_sum_24h`, ratio, hours) | median-impute (+ missing flag) → `log1p` → standardise | pass through; missing gap → −1 |
| Other numerics | median-impute → standardise | pass through |
| Amount | `amt_log` | `amt` |
| `category` | one-hot, unseen category → all zeros | ordinal, unseen category → −1 |
| Output (on valid) | 26 columns, 0 NaN | 12 columns, 0 NaN (a card's first transaction has `hours_since_prev_txn` = −1) |

**Design rules:**
- **Allow-list:** `ColumnTransformer(remainder="drop")` passes only named features. IDs (`cc_num`, `trans_num`), the label, `gender`, `merchant` and raw coordinates **can't** reach the model, and a test enforces this.
- **Nothing is learned outside `fit`:** imputation medians and scaler statistics come from the data passed to `fit`. A test checks that the scaler's mean equals the *training* mean and doesn't change on `transform`.
- **Unseen categories don't crash the API:** `handle_unknown` is set for both encoders.
- **One code path:** in Phase 3 the model is appended to this pipeline and saved as one artifact, so the API runs exactly what was trained (no training/serving skew).

---

## 6. Where we changed the guide's approach, and why

| Guide | What we did | Why |
|---|---|---|
| `g.rolling(...).to_numpy()`, assuming row order matches | Same approach, plus an **assertion** that the rolling result's (card, time) keys match the sorted frame row by row | In pandas 3, `groupby().rolling(on=...)` returns a (card, time) index, not the original index. An order mismatch would silently assign features to the wrong rows |
| Velocity computed per split file | Computed **once on the full timeline**, then split again | The first validation transactions need their card's train-period history. Each row still uses only its own past, which is what the API will see |
| Counts only | Added `amt_sum_24h` and `hours_since_prev_txn` | The guide's step 2.3 says "counts/sums", and EDA Q6 recommended time since the previous transaction |
| Ruff naming rules | Ignore `N803`/`N806` | scikit-learn's convention is an uppercase `X` |

---

## 7. Known limitations

- **Same-timestamp transactions on one card:** rolling counts exclude them (window ends just before *t*), while the running mean includes earlier rows at the same timestamp. That's rare and harmless here, but documented.
- **New cards:** the 11 cards first seen in validation have no history. Their first transaction gets ratio 1.0 and an imputed gap, plus a missing flag for linear models.
- **Age is a possible fairness concern.** It's included per the guide; check error rates by age band in Phase 3.
- **Serving needs history:** in the API, history features require the card's recent transactions from PostgreSQL (Phase 6). `add_velocity` defines the exact semantics the API must match.
