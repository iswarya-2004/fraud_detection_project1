# Problem Framing: Intelligent Fraud Detection & Risk Prediction System

> **Document purpose:** Define *what* we are solving, *why* it matters, *how* we will measure success, and *what limits* the solution must respect before any data exploration or modelling begins.
>
> **Status:** Draft. Every item marked **[ASSUMPTION]** must be validated with business, risk, compliance, or engineering stakeholders before it is treated as a requirement.

---

## Table of Contents

1. [Business Goal](#1-business-goal)
2. [ML Problem](#2-ml-problem)
3. [Success Metrics](#3-success-metrics)
4. [Constraints](#4-constraints)
5. [Cost of Wrong Predictions](#5-cost-of-wrong-predictions)
6. [Problem Summary](#6-problem-summary)
7. [Interview Preparation](#7-interview-preparation)
8. [Assumptions Register](#8-assumptions-register)

---

## 1. Business Goal

### 1.1 Why are we building this?

Every payment platform (bank, card issuer, wallet, e-commerce checkout) loses money to fraudulent transactions: stolen cards, account takeover, fake merchants, and similar abuse. When fraud succeeds, the business usually pays for it through:

- **Direct losses:** refunds and chargebacks paid back to the real cardholder.
- **Operational costs:** analysts investigating cases, chargeback fees, dispute handling.
- **Reputational and regulatory risk:** customers lose trust; regulators expect reasonable fraud controls.

Many organisations start with **hand-written rules** (for example, "block if amount > X and country ≠ home country"). Rules are easy to understand but:

- They are rigid. Fraudsters learn the thresholds and stay just below them.
- They cannot easily combine dozens of weak signals into one strong signal.
- They often produce many false alarms, which annoy genuine customers.

### 1.2 The core tension

The goal is **not** simply "catch all fraud". Blocking every transaction would catch 100% of fraud and destroy the business. The real goal has two sides:

| Objective | What it means | What goes wrong if ignored |
|---|---|---|
| **Reduce fraud losses** | Catch as many fraudulent transactions as possible, especially high-value ones | Money lost to chargebacks; fraud rings scale up |
| **Protect customer experience** | Let legitimate customers pay without friction | Declined cards at checkout, angry customers, lost revenue, customers switching provider |

> **Business goal statement:** Reduce financial losses from fraudulent transactions while keeping the number of legitimate customers who are blocked or challenged within an acceptable, business-defined limit.

### 1.3 Practical example

A customer who normally shops in their home city suddenly makes a large electronics purchase online, at 3 AM, from a new device.

- A **rule** might block it outright, even though the customer may simply be travelling.
- An **ML model** can weigh *all* signals together (device history, spending pattern, merchant risk, time since last transaction) and output a **probability**, so the business can decide to *approve*, *step up* (for example, ask for an OTP), or *block*.

**[ASSUMPTION]** The business can take graded actions (approve / step-up verification / manual review / block) and not only a binary approve/block. This needs confirmation from the product and operations teams.

---

## 2. ML Problem

### 2.1 Why binary classification?

Each transaction ends up with one of two outcomes:

| Label | Meaning | Value |
|---|---|---|
| **Fraudulent** | Confirmed fraud (for example, a chargeback flagged as fraud, or analyst-confirmed) | `1` (positive class) |
| **Legitimate** | Genuine transaction by the real customer | `0` (negative class) |

Because the target has exactly two classes, this is a **supervised binary classification** problem:

- **Input (X):** features describing a transaction and its context, such as amount, time, merchant category, and the customer's recent behaviour.
- **Output (y):** fraud label, 0 or 1.
- **Learned function:** `f(X) → P(fraud | X)`, a probability between 0 and 1.

> **Beginner note:** "Supervised" means we learn from historical examples where we already know the answer (the label). The model learns the patterns that separated past fraud from past legitimate transactions.

**[ASSUMPTION]** Historical transactions have reliable fraud labels. In real systems, labels often arrive **late** (a chargeback can take weeks) and can be **noisy** (some fraud is never reported). The labelling source and label delay must be confirmed once the dataset is available.

### 2.2 Why the model must also *rank* transactions

A plain "yes/no" answer is not enough. We need the model to output a **fraud probability (risk score)** so that transactions can be **ranked from most to least risky**.

| Approach | Output | Limitation / Benefit |
|---|---|---|
| Hard classification | `0` or `1` | Threshold is baked in; the business cannot adjust it; no way to prioritise |
| Probability / risk score | e.g. `0.02`, `0.47`, `0.93` | Business chooses the threshold; can rank and prioritise; supports multiple action tiers |

Why ranking matters in practice:

1. **Limited review capacity.** If analysts can review only a fixed number of cases per day, they should review the *riskiest* ones first.
2. **Adjustable thresholds.** The business can tighten the threshold during a fraud attack, or loosen it during peak sales, **without retraining** the model.
3. **Tiered decisions.** One score can drive several actions:

   | Risk score band | Example action |
   |---|---|
   | Low | Approve automatically |
   | Medium | Step-up verification (OTP, 3-D Secure) |
   | High | Send to manual review or block |

   **[ASSUMPTION]** The band boundaries are illustrative only. Real thresholds must be chosen from validation data and agreed with the business based on cost and review capacity.

4. **Calibration.** If a score of `0.8` really means "about 80% of transactions like this are fraud", the score can be used directly in cost calculations. Raw model outputs are not always calibrated, so calibration should be checked during evaluation.

---

## 3. Success Metrics

### 3.1 Why accuracy is misleading

Fraud datasets are **highly imbalanced**: fraud is a very small fraction of all transactions.

**Illustrative example (not real project data):** suppose 1 in every 1,000 transactions is fraud.

| Model | What it does | Accuracy | Fraud caught |
|---|---|---|---|
| "Always predict legitimate" | Never flags anything | **99.9%** | **0%** |

A model that does *nothing* scores 99.9% accuracy. Accuracy is dominated by the majority class, so it hides the only thing we care about: **how well we find the rare fraud cases**.

> **Rule of thumb:** On imbalanced problems, use metrics that focus on the **positive (fraud) class**.

### 3.2 The confusion matrix (foundation for every metric)

|  | **Predicted Fraud (1)** | **Predicted Legit (0)** |
|---|---|---|
| **Actual Fraud (1)** | True Positive (TP): fraud caught | False Negative (FN): fraud missed |
| **Actual Legit (0)** | False Positive (FP): good customer flagged | True Negative (TN): good customer approved |

### 3.3 Metric definitions

| Metric | Formula | Plain-English question it answers | Fraud example |
|---|---|---|---|
| **Precision** | TP / (TP + FP) | "Of the transactions we flagged, how many were really fraud?" | Low precision means analysts waste time and customers get blocked unnecessarily |
| **Recall** (Sensitivity, TPR) | TP / (TP + FN) | "Of all real fraud, how much did we catch?" | Low recall means fraud slips through and the business pays the losses |
| **F1-score** | 2 × (P × R) / (P + R) | "What is a single balanced score of precision and recall?" | Useful for quick comparison, but treats FP and FN as equally costly, which is rarely true in fraud |
| **False Positive Rate (FPR)** | FP / (FP + TN) | "What share of legitimate customers did we wrongly flag?" | Directly measures customer friction |
| **PR-AUC** (Average Precision) | Area under the Precision–Recall curve | "Across *all* thresholds, how well does the model rank fraud above legitimate?" | Main threshold-independent metric for model comparison |
| **Recall @ fixed FP budget** | Recall measured at the threshold where FPR (or the number of alerts) equals an agreed limit | "If we can only afford to bother X% of good customers, how much fraud do we catch?" | Main **business-aligned** metric |

### 3.4 Why PR-AUC instead of ROC-AUC?

- **ROC-AUC** plots Recall vs. FPR. Because FPR divides by the huge number of legitimate transactions (TN is very large), it can look excellent even when the model raises many false alarms.
- **PR-AUC** plots Precision vs. Recall. Precision directly penalises false positives relative to the small number of positives, so it is **much more sensitive to performance on the rare class**.
- **Baseline difference:** a random model has ROC-AUC = 0.5 regardless of imbalance, but PR-AUC ≈ the **fraud rate** (for example, ≈0.001 if fraud is 0.1%). That makes PR-AUC improvements easier to interpret against a trivial baseline.

ROC-AUC can still be reported as a secondary metric, but it should not drive model selection.

### 3.5 Why "Recall at a fixed false-positive budget"?

PR-AUC tells us which model **ranks** better overall, but production uses **one threshold** (or a few). The business usually has a hard limit, for example:

- "We cannot decline more than a certain % of legitimate transactions," or
- "Our review team can handle only N alerts per day."

So we fix the FP side (the budget) and ask: **at that budget, which model catches the most fraud?**

**[ASSUMPTION]** The actual FP budget (FPR limit or daily alert capacity) is **not yet defined**. It must come from operations and product stakeholders.

### 3.6 Metric hierarchy for this project

| Role | Metric | Used for |
|---|---|---|
| **Primary (offline model selection)** | PR-AUC | Comparing models and feature sets |
| **Primary (business alignment)** | Recall @ fixed FP budget | Choosing the deployable model and threshold |
| **Supporting** | Precision, Recall, F1 at the chosen threshold; confusion matrix | Reporting and sanity checks |
| **Secondary** | ROC-AUC, calibration (e.g. Brier score, reliability curve) | Completeness; checking whether scores are trustworthy as probabilities |
| **Business (post-deployment)** | Fraud loss prevented, chargeback rate, customer complaint/decline rate | Proving real-world value |

> **Important:** No target values are set in this document. Targets should be set **after** establishing a baseline (for example, the current rules engine or a simple logistic regression) on the actual data.

---

## 4. Constraints

| Constraint | Why it matters in fraud detection | Design implication |
|---|---|---|
| **Prediction latency** | Card authorisation happens while the customer waits at checkout; scoring must fit within the payment flow's time budget | Lightweight model, precomputed features, fast inference service. **[ASSUMPTION]** Exact latency SLA (e.g. p95/p99 in ms) is not yet defined |
| **Explainability** | Analysts must understand *why* a case was flagged; customers may dispute declines; regulators may require justification for automated decisions | Prefer interpretable or explainable models (e.g. tree models + SHAP); produce per-prediction reason codes |
| **Class imbalance** | Fraud is rare, so models can ignore it and still look "accurate" | Imbalance-aware metrics (Section 3), class weights or resampling **on training data only**, stratified splits, threshold tuning |
| **Scalability** | Transaction volume can spike (holidays, sales events) | Stateless, horizontally scalable scoring service; efficient feature computation. **[ASSUMPTION]** Peak throughput (TPS) not yet known |
| **Concept drift** | Fraudsters adapt; behaviour changes over time | Time-based validation splits, drift monitoring, a scheduled retraining strategy |
| **Label delay & noise** | Confirmed fraud labels may arrive weeks later | Evaluate on data whose labels have "matured"; account for delay in monitoring |
| **Data leakage** | Features using information not available at transaction time give fake-good offline results | Every feature must be computable *at the moment of the transaction*; use time-ordered train/validation/test splits |
| **Privacy & compliance** | Transaction data contains sensitive personal and financial information | Data minimisation, access control, no raw PII in logs. **[ASSUMPTION]** Applicable regulations (e.g. PCI-DSS, GDPR, local banking rules) must be confirmed |
| **Fairness** | Features correlated with protected attributes could lead to unfair treatment | Avoid protected attributes; review model behaviour across customer segments where legally allowed |

### 4.1 Production requirements (minimum expectations)

A model that works in a notebook is not a production system. At minimum, a production-grade fraud system needs:

1. **Reproducible training pipeline:** versioned data, code, and model artifacts.
2. **Serving API:** a documented input/output contract, input validation, and graceful failure handling.
3. **Fallback behaviour:** if the model or feature store is unavailable, a defined safe default (for example, fall back to rules). **[ASSUMPTION]** Fallback policy must be agreed with the business.
4. **Monitoring:** latency, error rate, score distribution, feature drift, alert volume, and (once labels mature) precision/recall.
5. **Threshold management:** thresholds stored as configuration, changeable without redeploying the model.
6. **Audit logging:** every decision is logged with model version, score, and reason codes for later investigation.
7. **Safe rollout:** shadow mode or champion/challenger testing before the model takes real decisions.

---

## 5. Cost of Wrong Predictions

### 5.1 The two types of error

| Error | What happened | Customer impact | Business impact |
|---|---|---|---|
| **False Positive (FP)**: legit flagged as fraud | A genuine customer's transaction is declined or challenged | Embarrassment at checkout, frustration, extra verification steps, possible loss of trust | Lost sale (merchant revenue/interchange), support calls, analyst review cost, risk of customer churn |
| **False Negative (FN)**: fraud passes as legit | A fraudulent transaction is approved | Real cardholder sees unauthorised charges; stress; needs card replacement | Direct financial loss (chargeback amount + fees), investigation cost, emboldened fraudsters, regulatory/reputational risk |

### 5.2 Why the costs are different

The two errors are **not equally expensive**, and their cost is **not constant**:

- **FN cost scales with transaction amount.** Missing fraud on a large purchase costs far more than missing it on a small one.
- **FP cost is partly hidden.** A single wrong decline looks cheap, but repeated declines push good customers to competitors, and that lifetime value is lost.
- **Action type changes FP cost.** A soft step-up (OTP) costs much less friction than a hard block.
- **Context matters.** A wrongly blocked high-value, long-tenured customer is a bigger loss than a wrongly challenged first-time user.

### 5.3 Practical example

| Scenario | Error | Consequence |
|---|---|---|
| A traveller's hotel payment abroad is blocked | FP | Customer stranded at check-in, calls support, may stop using the card |
| A stolen card is used for several small "test" transactions that are approved | FN | Fraudster confirms the card works and then makes a large purchase |
| Model flags a high-value purchase and requests OTP; real customer passes | FP (soft) | Minor friction; transaction completes |

### 5.4 How this affects modelling decisions

Because FP and FN costs differ:

- We **do not** use a default threshold of `0.5`. The threshold is chosen to **minimise expected cost** or to **maximise recall within the FP budget**.
- A simple expected-cost view for choosing a threshold:

  ```
  Expected Cost = (FN count × average cost of missed fraud)
                + (FP count × average cost of a false alarm)
  ```

- Optionally, cost-sensitive learning (class weights) or amount-weighted evaluation can align training with business cost.

**[ASSUMPTION]** The actual cost of an FP and an FN (in currency) is **unknown**. Finance and risk teams must provide estimates before cost-based threshold selection is possible. Until then, the fixed FP-budget approach (Section 3.5) is used.

---

## 6. Problem Summary

### 6.1 End-to-end flow

```mermaid
flowchart TD
    A["Business Goal<br/>Reduce fraud losses without<br/>blocking legitimate customers"] --> B["ML Task<br/>Supervised binary classification<br/>Fraud = 1, Legit = 0"]
    B --> C["Model Output<br/>Fraud probability (risk score)<br/>for each transaction"]
    C --> D{"Decision Layer<br/>Business-defined thresholds"}
    D -->|Low risk| E["Approve"]
    D -->|Medium risk| F["Step-up verification<br/>(e.g. OTP)"]
    D -->|High risk| G["Manual review / Block"]
    E --> H["Business Outcome<br/>Lower fraud losses<br/>+ low customer friction"]
    F --> H
    G --> H
    H --> I["Monitoring & Feedback<br/>Confirmed labels, drift, metrics"]
    I -->|Retrain / re-tune thresholds| B
```

> If Mermaid does not render in your viewer, here is the same flow in text:
>
> `Business Goal → ML Task (binary classification) → Risk Score → Threshold-based Decision (Approve / Step-up / Review-Block) → Business Outcome → Monitoring & Feedback → (retrain)`

### 6.2 One-paragraph summary

We want to reduce fraud losses without hurting genuine customers. We frame this as a **supervised binary classification** problem that outputs a **fraud probability** for each transaction. That score lets us **rank** transactions and apply **business-controlled thresholds** to approve, challenge, or block. Because fraud is rare and the two error types have different costs, we judge models by **PR-AUC** and **Recall at a fixed false-positive budget**, not by accuracy. The system must be **fast, explainable, scalable, and monitored**, because fraud patterns change over time.

---

## 7. Interview Preparation

### 7.1 Core question: "How did you translate the business problem into an ML problem?"

**Interview-ready answer (about 60–90 seconds):**

> "I started from the business objective, which was to reduce fraud losses without blocking legitimate customers, so there were two competing goals from the beginning.
>
> Since each transaction is ultimately either fraudulent or legitimate, and we have historical labels, I framed it as a **supervised binary classification** problem with fraud as the positive class. But I deliberately had the model output a **probability** rather than a hard label, because the business needs to **rank** transactions. That lets operations set thresholds based on their review capacity and risk appetite, and use tiered actions like approve, step-up verification, or block, without retraining the model.
>
> For evaluation, I didn't use accuracy, because with heavy class imbalance a model that predicts 'legitimate' for everything looks highly accurate while catching zero fraud. Instead I used **PR-AUC** to compare models and **Recall at a fixed false-positive budget** to pick the operating threshold, because that maps directly to the business question: 'If we can only afford to inconvenience this many good customers, how much fraud do we catch?'
>
> I also made the constraints explicit early: low latency because scoring sits in the payment path, explainability for analysts and disputes, time-based validation to avoid leakage and reflect drift, and the fact that false negatives and false positives have different costs, so the threshold is a business decision, not a default of 0.5."

**Structure to remember:** *Goal → Label → Output → Metric → Constraints → Decision.*

### 7.2 Related interview questions

<details>
<summary><b>Q1. Why not use accuracy for fraud detection?</b></summary>

Because the data is highly imbalanced. If fraud is a tiny fraction of transactions, a model that always predicts "legitimate" achieves very high accuracy while catching no fraud at all. Accuracy is dominated by true negatives. Metrics like precision, recall, and PR-AUC focus on the positive class, which is the one we care about.
</details>

<details>
<summary><b>Q2. Why PR-AUC over ROC-AUC for this problem?</b></summary>

ROC-AUC uses the false-positive rate, which divides by the very large number of legitimate transactions. Even many false alarms produce a small FPR, so ROC-AUC can look excellent while precision is poor. PR-AUC uses precision, which directly reflects how many flagged cases are really fraud, so it is more sensitive to performance on the rare class. Also, a random model's PR-AUC equals the fraud rate, which gives a clear baseline. I still report ROC-AUC as a secondary metric.
</details>

<details>
<summary><b>Q3. How do you choose the decision threshold?</b></summary>

Not by defaulting to 0.5. I choose it on a validation set (time-based, separate from test) using business constraints: either the threshold that **maximises recall while keeping the false-positive rate or alert volume within the agreed budget**, or, if the business provides FP and FN cost estimates, the threshold that **minimises expected cost**. The threshold is stored as configuration so it can be adjusted, for example during a fraud attack, without retraining.
</details>

<details>
<summary><b>Q4. How do you handle class imbalance?</b></summary>

At several levels:
1. **Evaluation:** imbalance-aware metrics (PR-AUC, recall at FP budget) and stratified or time-based splits.
2. **Training:** class weights or `scale_pos_weight` in gradient boosting, or resampling (e.g. undersampling or SMOTE) applied **only to the training set**, never to validation or test.
3. **Decision:** threshold tuning, which is often more effective than resampling.

I compare these against a baseline rather than assuming resampling always helps, because it can distort probability calibration.
</details>

<details>
<summary><b>Q5. Which is worse, a false positive or a false negative?</b></summary>

It depends on context, and that is why the threshold is a business decision. A false negative causes direct financial loss that grows with the transaction amount. A false positive causes customer friction, lost sales, and possible churn, which is harder to measure but real. A soft action like OTP makes a false positive cheaper than a hard block. So I would work with risk and finance to estimate both costs, and if those aren't available yet, use a fixed FP budget agreed with operations.
</details>

### 7.3 Bonus quick-fire questions

| Question | Short answer |
|---|---|
| Why time-based splits instead of random splits? | Fraud patterns drift over time; random splits leak future information and overestimate performance |
| What is data leakage in fraud? | Using features not available at transaction time (e.g. a chargeback flag, or aggregates that include future transactions) |
| How would you explain a single prediction? | SHAP values or reason codes showing which features pushed the score up or down |
| What happens after deployment? | Monitor latency, score distribution, drift, alert volume, and delayed-label precision/recall; retrain when performance degrades |

---

## 8. Assumptions Register

All assumptions below must be validated before they are treated as requirements. **No dataset details, performance numbers, or business targets are defined in this document.**

| # | Assumption | Validate with | Status |
|---|---|---|---|
| A1 | Historical transactions have fraud labels (0/1) that are reliable enough for supervised learning | Data/Risk team | Open |
| A2 | Label source and label delay (e.g. chargeback lag) are known | Data/Risk team | Open |
| A3 | Business supports graded actions (approve / step-up / review / block) | Product, Operations | Open |
| A4 | A false-positive budget (FPR limit or daily alert capacity) will be defined | Operations, Product | Open |
| A5 | Estimated monetary cost of FP and FN can be provided | Finance, Risk | Open |
| A6 | Real-time latency SLA (e.g. p95/p99) for scoring | Engineering, Payments | Open |
| A7 | Peak throughput (transactions per second) | Engineering | Open |
| A8 | Explainability and regulatory requirements (e.g. reason codes, applicable regulations) | Compliance, Legal | Open |
| A9 | Fallback behaviour if the model is unavailable | Engineering, Risk | Open |
| A10 | Features can be computed using only information available at transaction time | Data Engineering | Open |

---

*Next step after this document: data understanding and exploratory data analysis (EDA), done only once the dataset and the assumptions above have been reviewed.*
