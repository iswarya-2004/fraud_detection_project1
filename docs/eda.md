# EDA Findings (Step 1.3)

> **Data:** train split only (1,296,675 transactions, 2019-01-01 → 2020-06-21). Validation and test were **not** explored, so they stay an honest estimate of future performance.
> **Notebook:** [`notebooks/01_eda.ipynb`](../notebooks/01_eda.ipynb) · **Figures:** [`docs/figures/`](figures/)
> **Caveat:** this is synthetic data (see [`data_card.md`](data_card.md)). Patterns are cleaner than in real fraud.

---

## Answers at a glance

| # | Question | Answer | What it means for features (Phase 2) |
|---|---|---|---|
| Q1 | Fraud rate overall and per category | **0.579%** overall. Highest in `shopping_net` (1.76%), `misc_net` (1.45%) and `grocery_pos` (1.41%); lowest in `health_fitness` (0.15%) | Use `category` (one-hot or target encoding fitted **on train only**) |
| Q2 | Amount, fraud vs legit | Median fraud **$396.51** vs legit **$47.28**. Fraud rate is 23% for $500–1,000 and 36% for $1,000–1,500. **No fraud above $1,376** | `amt` is the strongest single signal. Add log-amount and the amount relative to the card's own history |
| Q3 | Hour and day of week | Fraud is concentrated at **22:00–03:59**: about 1.4–2.9% fraud rate vs about 0.1% at other hours. Day of week matters much less (0.46% Mon → 0.71% Fri) | `hour` (or a night flag) is very strong. Day of week is weak |
| Q4 | Customer age | U-shaped: highest at **75+ (0.90%)** and **under 25 (0.63%)**, lowest at 35–45 (0.43%) | Age at transaction time is a candidate, but review it for fairness (age can be a protected attribute) |
| Q5 | Transactions per card | Median **1,054** per card (range 7 – 3,123) over 18 months. 983 cards | There's plenty of history per card for behavioural features |
| Q6 | Does fraud burst on one card? | **Yes.** A fraud card has a median of **10** frauds, spread over a median of **45 hours**. The gap between consecutive frauds has a median of **1.1 h**, vs 4.6 h between consecutive legit transactions | Velocity features (transaction count and amount in the last 1 h / 24 h) and time since the card's previous transaction |

---

## Q1. Fraud rate overall and per category

- **Overall:** 7,506 fraud out of 1,296,675 transactions = **0.579%**. A model that always says "legit" would be 99.4% accurate and useless, which confirms the metric choice in [`problem.md`](problem.md).
- **By category:**

| Category | Transactions | Fraud | Fraud rate | Share of all fraud |
|---|---|---|---|---|
| shopping_net | 97,543 | 1,713 | 1.76% | 22.8% |
| misc_net | 63,287 | 915 | 1.45% | 12.2% |
| grocery_pos | 123,638 | 1,743 | 1.41% | 23.2% |
| shopping_pos | 116,672 | 843 | 0.72% | 11.2% |
| gas_transport | 131,659 | 618 | 0.47% | 8.2% |
| misc_pos | 79,655 | 250 | 0.31% | 3.3% |
| grocery_net | 45,452 | 134 | 0.29% | 1.8% |
| travel | 40,507 | 116 | 0.29% | 1.6% |
| entertainment | 94,014 | 233 | 0.25% | 3.1% |
| personal_care | 90,758 | 220 | 0.24% | 2.9% |
| kids_pets | 113,035 | 239 | 0.21% | 3.2% |
| food_dining | 91,461 | 151 | 0.17% | 2.0% |
| home | 123,115 | 198 | 0.16% | 2.6% |
| health_fitness | 85,879 | 133 | 0.15% | 1.8% |

- **Takeaway:** three categories hold **58%** of all fraud. Online categories (`*_net`) are high-risk, which matches real card-not-present fraud.

![Fraud rate by category](figures/fraud_rate_by_category.png)

## Q2. Amount distribution: fraud vs legit (log scale)

| Percentile | Legit | Fraud |
|---|---|---|
| 5% | $2.44 | $9.10 |
| 25% | $9.61 | $245.66 |
| **50%** | **$47.28** | **$396.51** |
| 75% | $82.54 | $900.88 |
| 95% | $189.90 | $1,083.99 |
| max | $28,948.90 | $1,376.04 |

| Amount band | Fraud rate |
|---|---|
| $0–10 | 0.16% |
| $10–50 | 0.32% |
| $50–100 | 0.01% |
| $100–200 | 0.09% |
| $200–300 | 2.52% |
| $300–500 | 8.59% |
| $500–1,000 | **23.08%** |
| $1,000–1,500 | **35.95%** |
| > $1,500 | 0.00% |

- Fraud has two clusters: small "test" charges (about $5–30) and large purchases ($250–1,100). Fraudsters often try a card with a small charge before making a big one.
- **Caution:** "no fraud above $1,500" is a simulator artefact (K1 in the data card). A real model must not learn "very large = safe". Consider capping or log-transforming amounts, and don't over-trust tree splits in that range.
- The chart plots each class as a **share of its own class**, because fraud is only 0.6% of rows and would be invisible on a shared count axis.

![Amount distribution](figures/amount_fraud_vs_legit.png)

## Q3. Fraud by hour of day and day of week

| Hours | Fraud rate | Note |
|---|---|---|
| 22:00–23:59 | **2.84–2.88%** | about 25× the daytime rate. 51% of all fraud |
| 00:00–03:59 | **1.42–1.53%** | 34% of all fraud |
| 04:00–21:59 | 0.09–0.14% | |

| Day | Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|---|
| Fraud rate | 0.46% | 0.58% | 0.66% | 0.68% | 0.71% | 0.61% | 0.49% |

- Hour is a very strong signal: **about 85% of fraud happens between 22:00 and 04:00**.
- Day of week varies by less than 2×, so it's a weak signal. Mon and Sun have the most legit traffic, which dilutes their rate.
- Transaction volume is about 50% higher from 12:00 to 23:59 than in the morning. That is a simulator pattern, so check it before reading too much into it.

![Fraud by time](figures/fraud_rate_by_time.png)

## Q4. Fraud by customer age

Age is computed at **transaction time** (`trans_time − dob`), so it doesn't use future information. Range: 13.9 to 95.6 years.

| Age | <25 | 25–35 | 35–45 | 45–55 | 55–65 | 65–75 | 75+ |
|---|---|---|---|---|---|---|---|
| Fraud rate | 0.63% | 0.48% | **0.43%** | 0.58% | 0.77% | 0.59% | **0.90%** |

- There is a mild U-shape: the oldest and youngest customers are most affected, and the effect is weaker than amount or hour.
- **Fairness note:** age may be a protected attribute under credit regulations. If it's used, document why and check error rates by age band.

![Fraud by age](figures/fraud_rate_by_age.png)

## Q5. How many transactions per card?

| Statistic | Transactions per card (18 months) |
|---|---|
| Cards | 983 |
| Min / 5% | 7 / 10 |
| 25% / **median** / 75% | 525 / **1,054** / 2,025 |
| 95% / max | 2,922 / 3,123 |

- Most cards have hundreds to thousands of transactions, so **per-card behaviour features** (typical amount, typical hour, usual distance) are possible.
- About 5% of cards have very little history, so features need sensible defaults for new or sparse cards. In production, this is the cold-start problem.

![Transactions per card](figures/transactions_per_card.png)

## Q6. Does fraud cluster in bursts on one card?

**Yes, strongly.**

| Measure | Value |
|---|---|
| Cards with ≥ 1 fraud | 762 of 983 (78%, unrealistically high; see data card K2) |
| Frauds per fraud card | median **10** (5th–95th percentile: 5–15) |
| Time from a card's first to last fraud | median **45 h**, 75th percentile 46 h, max 69 h |

Gap between consecutive transactions on the same card:

| | Fraud → fraud | Legit → legit |
|---|---|---|
| 25% | 0.36 h | 1.68 h |
| **Median** | **1.08 h** | **4.62 h** |
| 75% | 5.83 h | 11.18 h |

Transactions on the same card in the past 24 h (including the current one):

| | Legit | Fraud |
|---|---|---|
| Median | 4 | 5 |
| 95th percentile | 11 | 9 |

- Fraud arrives as a **burst of about 10 transactions within about 2 days**, packed about 4× more tightly than normal spending.
- A **plain 24 h count is only a weak signal** (median 5 vs 4), because legit cards are also busy. Better candidates: **time since the card's previous transaction**, **amount compared with the card's usual amount**, and **night-time count in the last few hours**.
- Velocity features must be computed **only from past transactions** (a rolling window that ends at the current transaction). See [`leakage_checklist.md`](leakage_checklist.md).

---

## Feature ideas for Phase 2

| Priority | Feature | Evidence |
|---|---|---|
| High | `amt`, `log_amt` | Q2 |
| High | `hour`, `is_night` (22:00–03:59) | Q3 |
| High | `category` | Q1 |
| High | Time since the card's previous transaction | Q6 |
| High | Amount ÷ the card's historical median amount (past only) | Q2 + Q5 |
| Medium | Transaction count and amount on the card in the last 1 h / 24 h | Q6 |
| Medium | Cardholder ↔ merchant distance | Not yet explored |
| Low / review | Age at transaction | Q4, fairness review needed |
| Low | Day of week | Q3 |
| **Never** | `trans_num`, `unix_time`, names, street, `is_fraud`-derived anything | Data card + leakage checklist |

## Open questions

- Does the fraud pattern by hour and amount still hold in the **validation** period? We'll check during model evaluation, not by exploring the validation data now.
- The fraud rate falls in later months (data card K4). How will we recalibrate the threshold for the validation and test periods?
- Is cardholder–merchant distance useful? It wasn't explored in this step.
