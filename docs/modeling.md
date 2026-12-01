# Modeling & Experiments (Phase 3)

> Steps 3.1–3.9 plus 2.5 (feature selection, moved here from Phase 2).
> **Data rule:** model choices, tuning and the threshold use **train** (CV) and **valid** only. **Test was scored once**, at the very end (section 8).
> **Caveat:** synthetic data with very clean fraud patterns (see [`data_card.md`](data_card.md)). These scores are far higher than real fraud data would give, so don't quote them as real-world performance.

---

## 1. Step 3.1: Experiment tracking (MLflow)

Every training run, CV experiment, tuning trial and the final model is logged to MLflow: parameters, metrics, figures and the model artifact.

| Item | Where |
|---|---|
| Run metadata | `mlflow.db` (SQLite, git-ignored) |
| Artifacts (figures, models) | `mlruns/` (git-ignored) |
| Experiment name | `fraud-detection` |
| Code | [`training/tracking.py`](../src/fraud/training/tracking.py) |

Browse the runs:

```powershell
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
# open http://127.0.0.1:5000
```

## 2. Steps 3.2–3.3: Baselines and candidate models

`python -m fraud.training.train`: each model is fitted on **train** (1,296,675 rows) and scored on **valid** (277,859 rows, fraud rate 0.44%). All non-dummy models use class weights.

| Model | Val PR-AUC | Val ROC-AUC | Recall @ 0.1% FPR | Recall @ 0.5% FPR | Recall @ 1% FPR | Brier | Fit time |
|---|---|---|---|---|---|---|---|
| **LightGBM** | **0.9736** | 0.9994 | **0.958** | 0.985 | 0.991 | 0.0011 | 80 s |
| XGBoost | 0.9677 | 0.9993 | 0.955 | 0.981 | 0.989 | 0.0022 | 66 s |
| Random Forest | 0.9220 | 0.9976 | 0.895 | 0.944 | 0.966 | 0.0025 | 189 s |
| Logistic regression (baseline) | 0.5458 | 0.9680 | 0.462 | 0.645 | 0.721 | 0.0611 | 19 s |
| Dummy (baseline) | 0.0044 | 0.5000 | 0 | 0 | 0 | 0.0044 | 4 s |

**Reading the table:**
- **Dummy = random guessing.** Its PR-AUC of 0.0044 equals the fraud rate, as expected. Every real model must beat it, and all do.
- **Logistic regression** is the simple, explainable baseline. Its ROC-AUC of 0.968 looks excellent, but its PR-AUC is only 0.546. This is exactly why we don't select models by ROC-AUC on imbalanced data (see [`problem.md`](problem.md)).
- **Tree models are much stronger.** Fraud here depends on *combinations* (high amount **and** night **and** a burst), which trees capture and a linear model can't.
- **LightGBM wins** on PR-AUC and on recall at every FP budget. It's also fast, so it goes forward to the imbalance experiment, feature selection and tuning.
- The FPR budgets (0.1% / 0.5% / 1%) are **illustrative**. The real budget is an open business question (assumption A4).

## 3. Step 3.5: Cross-validation strategy (time-series split)

Experiments that *choose* something (imbalance strategy, features, hyperparameters) use **5-fold `TimeSeriesSplit` on the train period only**, scored by PR-AUC. Code: [`training/cv.py`](../src/fraud/training/cv.py).

```
fold 0: [train ][val]
fold 1: [train      ][val]
fold 2: [train           ][val]
fold 3: [train                ][val]
fold 4: [train                     ][val]       <- all inside 2019-01 … 2020-06
```

- **Why not shuffled K-fold?** It would train on the future and validate on the past (leakage rule L8).
- **Why not just one valid split?** One split gives one number. Five folds show the **spread**, which turns out to matter a lot (next section).
- The whole pipeline is **cloned and refitted per fold**, so imputation, scaling and resampling only ever see that fold's training rows.

## 4. Step 3.4: Imbalance strategies

`python -m fraud.training.experiments imbalance --model lgbm`: LightGBM with default settings; only the imbalance handling changes.

| Strategy | How | CV PR-AUC mean ± std | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
|---|---|---|---|---|---|---|---|
| **Class weights** | `class_weight="balanced"`: each fraud counts ~170× in the loss | **0.9746 ± 0.0088** | 0.963 | 0.965 | 0.980 | 0.982 | 0.983 |
| Undersampling | Randomly drop legit rows to 1 fraud : 10 legit (training folds only) | 0.9667 ± 0.0129 | 0.947 | 0.956 | 0.975 | 0.977 | 0.979 |
| SMOTE | Synthesize frauds up to 1 : 10 (training folds only) | 0.8349 ± 0.1619 | 0.960 | 0.964 | **0.604** | 0.974 | **0.673** |
| None | Plain training | 0.7482 ± 0.1868 | 0.962 | 0.961 | **0.513** | **0.581** | 0.724 |

**Decision: class weights.** Highest mean, smallest spread, and nothing extra to maintain in production.

**What we learned:**
- **Stability matters as much as the mean.** With no handling or SMOTE, the model is excellent on some folds and collapses on others. A single validation split could have landed on a "good" fold and hidden this. That's exactly why we cross-validate.
- **Undersampling is a close second** and trains on about 10× fewer rows, so it's a useful option if training time ever matters.
- **SMOTE caveat:** it interpolates between frauds, including the ordinal-encoded `category`, which creates "in-between" categories that don't exist. `SMOTENC` handles categorical columns properly; it wasn't pursued because class weights already win.
- **Resampling is inside the pipeline**, so it touches only training folds. Resampling *before* splitting would leak synthetic copies of validation frauds into training.

## 5. Step 2.5: Feature selection (moved here from Phase 2)

`python -m fraud.training.experiments features --model lgbm --candidates distance_km day_of_week amt_to_card_mean_ratio`

### 5.1 Diagnostics (one LightGBM fitted on train; SHAP on a 20k-row train sample)

| Feature | SHAP share | Split-count importance | Univariate PR-AUC lift (Phase 2) |
|---|---|---|---|
| `amt` | **20.1%** | 16.1% | 32× |
| `txn_count_24h` | **15.5%** | 5.6% | 1.1× |
| `category` | 14.8% | 14.0% | — |
| `amt_sum_24h` | 12.3% | 13.0% | 39× |
| `is_night` | 9.8% | 1.6% | 3.2× |
| `hour` | 6.9% | 9.4% | 3.0× |
| `age` | 6.5% | 13.4% | 1.2× |
| `hours_since_prev_txn` | 6.5% | 10.1% | 2.4× |
| `amt_to_card_mean_ratio` | 3.5% | 7.2% | 24× |
| `distance_km` | 2.2% | 6.6% | 1.0× |
| `day_of_week` | 1.7% | 2.5% | 1.0× |
| `txn_count_1h` | **0.35%** | 0.5% | 3.5× |

- **Correlated pair:** `amt` ↔ `amt_to_card_mean_ratio`, Spearman r = 0.97.
- **Interactions matter:** `txn_count_24h` looked useless on its own (1.1×) but is the 2nd most important feature *in the model*. A burst of transactions only means something together with amount and time. That's why we never select features on univariate scores alone.
- **Split counts vs SHAP disagree:** `age` and `distance_km` are split on often but move predictions little. Split counts reward features with many distinct values; SHAP measures actual impact, so we trust SHAP.

### 5.2 Ablation (5-fold time-series CV, class weights)

| Feature set | CV PR-AUC | Change |
|---|---|---|
| All 12 features | 0.9746 ± 0.0088 | — |
| − `txn_count_1h` | 0.9751 | +0.0005 |
| − `distance_km` | 0.9750 | +0.0004 |
| − `day_of_week` | 0.9754 | +0.0008 |
| − `amt_to_card_mean_ratio` | 0.9741 | −0.0005 |
| − all four | 0.9748 | +0.0002 |

**Decision:** drop `txn_count_1h`, `distance_km` and `day_of_week`; keep `amt_to_card_mean_ratio`.
- Removing any of the three loses nothing, and the model and API get simpler. The API no longer needs merchant coordinates or a 1-hour history query.
- `amt_to_card_mean_ratio` is the only removal that lowered the score, and it carries a clear business meaning ("unusually large for this card").
- **Honesty note:** every difference above is smaller than the fold-to-fold spread (±0.008). This is a *simplicity* decision backed by "no measurable loss", not a claim that dropping features improves accuracy.

## 6. Step 3.6: Hyperparameter tuning (Optuna)

`python -m fraud.training.tune --model lgbm --imbalance weights --trials 50 --drop txn_count_1h distance_km day_of_week`

| Setting | Value |
|---|---|
| Objective | Mean PR-AUC over the 5 time-series CV folds (train period only) |
| Sampler | TPE (Bayesian), seed 42 |
| Pruner | `MedianPruner`: stops a trial after any fold where it's below the median of earlier trials at that fold |
| Trials | 50: **34 completed, 16 pruned** (93 min on 14 CPU cores) |
| Tracking | One parent MLflow run + one nested run per trial; study saved in `optuna.db` (resumable) |

**Best parameters** (saved to [`configs/best_params_lgbm.json`](../configs/best_params_lgbm.json)):

| Parameter | Default | Tuned | Meaning |
|---|---|---|---|
| `n_estimators` | 400 | 600 | Number of trees |
| `learning_rate` | 0.05 | 0.0445 | How much each tree corrects the previous ones |
| `num_leaves` | 63 | 56 | Tree complexity |
| `min_child_samples` | 20 | 109 | Minimum rows per leaf; higher = smoother, less overfitting |
| `subsample` | 1.0 | 0.97 | Share of rows each tree sees |
| `colsample_bytree` | 1.0 | 0.83 | Share of features each tree sees |
| `reg_lambda` | 0 | 1.26 | L2 penalty on leaf values |

**Result:**

| | CV PR-AUC | Fold range |
|---|---|---|
| Defaults (9 features) | 0.9748 | — |
| **Tuned (trial 22)** | **0.9776 ± 0.0068** | 0.969 – 0.984 |
| Median completed trial | 0.9769 | |
| Worst completed trial | 0.9248 | |

**Honest reading:** tuning added about **+0.003 PR-AUC**, smaller than the fold-to-fold spread. On this data most reasonable settings already work well; the median trial is within 0.001 of the best. The biggest wins in this project came from **features** (Phase 2) and **class weights** (step 3.4), not from tuning. That's common on tabular data and worth saying in an interview.

## 7. Step 3.7: Evaluation on validation (all decisions made here)

`python -m fraud.training.evaluate --model lgbm --fp-cost 10`: the tuned pipeline is fitted on **train** and evaluated on **valid**. Full numbers are in [`reports/final_metrics.json`](../reports/final_metrics.json).

![PR curve and calibration](figures/model_pr_calibration.png)

### 7.1 Threshold-free metrics (valid)

| PR-AUC | ROC-AUC | Recall @ 0.1% FPR | Recall @ 0.5% FPR | Recall @ 1% FPR | Brier |
|---|---|---|---|---|---|
| **0.9756** | 0.9992 | 0.962 | 0.985 | 0.992 | 0.0009 |

### 7.2 Cost-based threshold

The threshold minimises the expected cost on valid:

```
cost = (sum of amounts of missed frauds) + FP_COST × (number of false alarms)
```

- **A missed fraud costs its amount** (the chargeback), per the project guide.
- **A false alarm costs `FP_COST`** (review time + customer friction). The business hasn't provided this number (assumption A5), so **$10 is an assumption**.

![Cost curve and confusion matrix](figures/model_cost_confusion.png)

**Chosen threshold: 0.404** (FP cost $10)

| | Predicted legit | Predicted fraud |
|---|---|---|
| **Actual legit** | 276,292 | 346 (FPR 0.13%) |
| **Actual fraud** | 37 | 1,184 |

Precision **77.4%** · Recall **97.0%** · F1 0.861 · 1,530 alerts in ~3.4 months · expected cost **$10,103** vs **$649,979** with no model.

**Sensitivity to the assumed false-alarm cost (valid):**

| FP cost | Threshold | Precision | Recall | Alerts | Expected cost |
|---|---|---|---|---|---|
| $2 | 0.023 | 41.9% | 98.7% | 2,877 | $5,779 |
| $5 | 0.383 | 76.3% | 97.1% | 1,553 | $8,357 |
| **$10** | **0.404** | **77.4%** | **97.0%** | **1,530** | **$10,103** |
| $25 | 0.404 | 77.4% | 97.0% | 1,530 | $15,293 |
| $50 | 0.728 | 86.7% | 95.3% | 1,343 | $22,712 |

The threshold is **stable between $5 and $25**, so the decision doesn't hinge on the exact assumption. Only at very cheap ($2) or very expensive ($50) false alarms does it move much.

### 7.3 Calibration: scores are a *ranking*, not probabilities

| Score range | Rows | Mean score | Actual fraud rate |
|---|---|---|---|
| < 0.01 | 274,168 | 0.0001 | 0.00% |
| 0.01 – 0.1 | 1,669 | 0.032 | 0.78% |
| 0.1 – 0.3 | 404 | 0.176 | 2.7% |
| 0.3 – 0.5 | 147 | 0.394 | 6.1% |
| 0.5 – 0.7 | 112 | 0.600 | **10.7%** |
| 0.7 – 0.9 | 120 | 0.809 | **16.7%** |
| ≥ 0.9 | 1,239 | 0.994 | 92.4% |

- **Mid-range scores are strongly over-confident.** A score of 0.6 means about 11% fraud, not 60%. That's the expected side-effect of class weights, which make each fraud count ~170× in training.
- **It doesn't affect** ranking, PR-AUC, recall at an FP budget, or the cost-based threshold, because all of these depend only on the *order* of scores.
- **It does matter** for any use of the score as a probability (for example, showing "60% likely fraud" to an analyst).
- **Decision:** the API (Phase 4) will call it a **risk score**, not a probability. **Follow-up:** fit an isotonic calibrator on a *separate, recent* window of labelled data. Calibrating on valid would reuse the data the threshold was chosen on.

### 7.4 Fairness check (valid, at threshold 0.404)

Gender is **not** a model input; age is.

| Group | Transactions | Frauds | Recall | FPR | Precision |
|---|---|---|---|---|---|
| Female | 152,301 | 686 | 95.9% | 0.15% | 74.2% |
| Male | 125,558 | 535 | 98.3% | 0.09% | 81.8% |
| Age < 25 | 24,088 | 68 | 100% | 0.12% | 70.8% |
| Age 25–45 | 116,610 | 501 | 97.6% | 0.16% | 73.0% |
| Age 45–65 | 91,770 | 393 | 94.9% | 0.14% | 75.1% |
| Age 65+ | 45,391 | 259 | 98.1% | 0.03% | 95.1% |

- Women see somewhat **lower recall** (−2.4 points) and **more false alarms** (0.15% vs 0.09%). Gender isn't an input, so this comes through correlated features such as category, age or spending patterns.
- These gaps are small and the groups have only a few hundred frauds each, so they're within plausible noise. Still, they're **flagged for monitoring per group in production** (Phase 7) and must be re-checked on real data.

## 8. Test set: scored once

Scored a single time, after every decision above was fixed. Same model, same threshold (0.404).

| Metric | Valid | **Test** |
|---|---|---|
| PR-AUC | 0.9756 | **0.9705** |
| ROC-AUC | 0.9992 | 0.9995 |
| Recall @ 0.1% FPR | 0.962 | 0.960 |
| Precision @ threshold | 77.4% | **74.8%** |
| Recall @ threshold | 97.0% | **96.1%** |
| FPR @ threshold | 0.13% | 0.11% |
| Frauds caught / total | 1,184 / 1,221 | **888 / 924** |
| False alarms | 346 | 299 |
| Expected cost ($10 FP) | $10,103 | **$12,869** |
| Cost with no model | $649,979 | $483,346 |

- **The test result holds up:** PR-AUC drops only 0.005 from valid to test, so we didn't overfit our choices to valid.
- On test, the model **would cut losses by about 97%** (from $483k to $12.9k) **under the $10 false-alarm assumption**, on synthetic data.
- The project guide's targets (NFR-2: PR-AUC ≥ 0.80, recall ≥ 0.80 on the time-based test set) are met, with the synthetic-data caveat.

## 9. Step 3.8: Explanations (SHAP)

![SHAP beeswarm](figures/model_shap_beeswarm.png)

**Global** (mean |SHAP| share, 5,000-row valid sample): `amt` 20.1% · `amt_sum_24h` 14.5% · `txn_count_24h` 14.0% · `category` 13.1% · `age` 8.9% · `hours_since_prev_txn` 8.5% · `is_night` 8.5% · `hour` 6.8% · `amt_to_card_mean_ratio` 5.6%

How to read the beeswarm (each dot is one transaction; red = high feature value):
- High `amt` and high `amt_sum_24h` push towards fraud (red dots on the right).
- `is_night = 1` pushes towards fraud.
- **High `txn_count_24h` pushes *away* from fraud.** Busy cards are mostly normal, regular users; a burst means something only together with high spend. This is the interaction that made it weak on its own but important in the model.

![SHAP waterfall](figures/model_shap_waterfall.png)

**Local** (the highest-scored true fraud in the sample): $854.79 spent at 23:00, $2,608 already spent in the previous 24 h, 13.8× the card's usual amount. The top 5 reasons (`amt`, `amt_sum_24h`, `hour`, `is_night`, `amt_to_card_mean_ratio`) are what the API will return to analysts.

> **Phase 4 note:** `category` is ordinal-encoded inside the model (it shows as `8` above). The API must translate reason values back to the category name for analysts.

## 10. Step 3.9: Serialisation and registry

| Item | Value |
|---|---|
| Registered model | `fraud-detector`, **version 1** |
| Alias | **`champion`** → version 1 |
| Load in code | `mlflow.sklearn.load_model("models:/fraud-detector@champion")` |
| What's saved | The whole pipeline: `FeatureBuilder` → preprocessing → LightGBM. One artifact, no training/serving skew |
| Threshold | Stored as the model version tag `threshold = 0.404119` (plus `fp_cost_assumed = 10`) |
| Format | skops (safe loading) with an explicit trusted-types allow-list ([`register.py`](../src/fraud/training/register.py)) |
| Check | The loaded registry model reproduces the valid PR-AUC exactly (0.9756) |

Promotion later = train a challenger → compare → move the `champion` alias. The API never changes.

See the [model card](model_card.md) for the summary intended for reviewers.
