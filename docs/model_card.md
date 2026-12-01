# Model Card: `fraud-detector` v1 (champion)

> A one-page summary of what the model is, how well it works, where it fails and how to use it safely. Details: [`modeling.md`](modeling.md). Raw numbers: [`reports/final_metrics.json`](../reports/final_metrics.json).

## Model details

| | |
|---|---|
| **Name / version** | `fraud-detector` v1, MLflow alias `champion` |
| **Date** | 2026-12-01 |
| **Type** | LightGBM gradient-boosted trees, binary classifier, class-weighted |
| **Pipeline** | `FeatureBuilder` (row features) → `ColumnTransformer` (encoding) → LightGBM, saved as one artifact |
| **Inputs** | A transaction (amount, category, timestamp, cardholder DOB) **plus** point-in-time card history: spend and count in the last 24 h, hours since the previous transaction, amount ÷ the card's previous mean |
| **Features used (9)** | `amt`, `amt_sum_24h`, `txn_count_24h`, `category`, `age`, `hours_since_prev_txn`, `is_night`, `hour`, `amt_to_card_mean_ratio` |
| **Output** | A **risk score** in [0, 1]. Review if score ≥ **0.404** (stored on the model version); the API blocks at ≥ 0.97 (a policy setting, [api.md §3](api.md#3-decisions-three-bands)) |
| **Hyperparameters** | [`configs/best_params_lgbm.json`](../configs/best_params_lgbm.json) (Optuna, 50 trials) |
| **Code** | [`src/fraud/training/`](../src/fraud/training/) |

## Intended use

- **For:** ranking card transactions by fraud risk and flagging those above the threshold for **review or step-up verification**, with the top SHAP reasons shown to an analyst.
- **Not for:** automatic final decisions without human review; credit or eligibility decisions; any use on real customer data before re-training and re-validating on real data.

## Training and evaluation data

- The Sparkov **synthetic** dataset ([data card](data_card.md)): 1.85M transactions, 999 cards, US-only, 2019–2020.
- **Time-based split:** train Jan 2019 – Jun 2020 (1,296,675 rows, 0.58% fraud) · valid Jun – Oct 2020 (277,859, 0.44%) · test Oct – Dec 2020 (277,860, 0.33%).
- Model choices used 5-fold time-series CV on train. The threshold was chosen on valid. **Test was scored once.**

## Performance

| Metric | Valid | **Test** |
|---|---|---|
| PR-AUC (primary) | 0.9756 | **0.9705** |
| Recall @ 0.1% FPR | 0.962 | 0.960 |
| Precision @ 0.404 | 77.4% | **74.8%** |
| Recall @ 0.404 | 97.0% | **96.1%** |
| False-positive rate @ 0.404 | 0.13% | 0.11% |
| Expected cost (FP = $10, assumed) | $10,103 | $12,869 (vs $483,346 with no model) |

Baselines on valid: random (dummy) PR-AUC 0.004 · logistic regression 0.546.

## Limitations and risks

1. **Synthetic data:** fraud patterns are far cleaner than real fraud (night-only, amounts capped at $1,376, 78% of cards affected). **Real-world performance will be much lower.** These numbers show the pipeline works; they don't predict production results.
2. **Scores are not calibrated probabilities:** a mid-range score of 0.6 corresponds to about 11% fraud. Use the score for ranking and thresholding only. *Follow-up:* isotonic calibration on a separate recent window.
3. **Threshold depends on an assumed cost:** the $10 false-alarm cost is not business-approved (assumption A5). The threshold is stable for $5–$25, but must be re-chosen when real costs are known.
4. **Drift:** the fraud rate falls over time (0.58% → 0.33%). The model and threshold need monitoring and periodic re-training (Phase 7).
5. **Cold start:** new cards have no history (11 in valid). Their history features fall back to defaults.
6. **Needs card history at serving time:** the API must compute the history features with exactly the same point-in-time rules ([`velocity.py`](../src/fraud/features/velocity.py)).
7. **Labels in real life arrive late (30–90 days)** and are noisy. This dataset has perfect, immediate labels.

## Fairness considerations

- **Not used as inputs:** gender, name, address, card number, merchant name.
- **Used:** age at transaction time, which is a protected attribute in some jurisdictions. Keep it only with documented justification and legal review.
- **Observed on valid:** recall for women 95.9% vs men 98.3%; FPR 0.15% vs 0.09%. Recall ranges from 94.9% to 100% across age bands. The gaps are small and partly noise, but **monitor per-group recall and FPR in production**.

## Explainability

- **Global:** amount, 24 h spend, 24 h transaction count and category dominate (SHAP).
- **Local:** each prediction can return its top 5 SHAP reasons (for example, "amount $855 · 24 h spend $2,608 · 23:00 · night · 13.8× the card's usual amount").

## How to use

```python
import mlflow
from mlflow import MlflowClient

model = mlflow.sklearn.load_model("models:/fraud-detector@champion")
version = MlflowClient().get_model_version_by_alias("fraud-detector", "champion")
threshold = float(version.tags["threshold"])

scores = model.predict_proba(transactions_with_history)[:, 1]
flag = scores >= threshold
```

The input DataFrame needs the cleaned transaction columns plus the history features produced by `fraud.features.velocity.add_velocity`.

In practice, use the API (`POST /v1/predict`, [`api.md`](api.md)). It builds the history features from the card's stored transactions with the same code (parity verified on real data), applies the decision bands and returns the top 5 reasons.
