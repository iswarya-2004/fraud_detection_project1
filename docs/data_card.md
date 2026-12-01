# Data Card: Sparkov Credit Card Transactions (Synthetic)

> **Step 1.1.** Where the data comes from, how to get exactly the same files, what is in them, and what they can and cannot tell us.
> Every number below was measured from the downloaded files on **2026-12-01**.

---

## 1. Source and licence

| Item | Value |
|---|---|
| Name | Credit Card Transactions Fraud Detection Dataset |
| Kaggle ID | [`kartik2112/fraud-detection`](https://www.kaggle.com/datasets/kartik2112/fraud-detection) |
| Generator | [Sparkov Data Generation](https://github.com/namebrandon/Sparkov_Data_Generation) (synthetic transaction simulator) |
| Licence | **CC0-1.0** (public domain), as reported by the Kaggle CLI on download |
| Downloaded | 2026-12-01 |
| Real customers? | **No.** All people, cards, merchants and transactions are simulated |

## 2. How to reproduce

```powershell
# from the project root, with the venv active
kaggle datasets download -d kartik2112/fraud-detection -p data/raw --unzip
python -m fraud.data.load      # verifies SHA-256, validates schema, prints a summary
```

At download time this public dataset did not need Kaggle API credentials. If Kaggle asks for them, create an API token at kaggle.com → Settings → API and save it as `%USERPROFILE%\.kaggle\kaggle.json`. **Never commit it.**

## 3. Files and checksums

| File | SHA-256 | Size (bytes) | Rows |
|---|---|---|---|
| `fraudTrain.csv` | `fd7139200dbfcbed0b6742bbe05a4f1abce532c4fef20918228a651647a3e75d` | 351,238,196 | 1,296,675 |
| `fraudTest.csv` | `12d553ab19440c752d2531ee1af44bb64f12cc3d3839f1649f19e81c230545f0` | 150,354,339 | 555,719 |

These hashes are also hard-coded in [`src/fraud/data/load.py`](../src/fraud/data/load.py) (`RAW_FILES`). `load_raw()` refuses to run if a file is missing or has changed.

## 4. Summary statistics

| | `fraudTrain.csv` | `fraudTest.csv` | Combined |
|---|---|---|---|
| Rows | 1,296,675 | 555,719 | 1,852,394 |
| Fraud rows | 7,506 | 2,145 | 9,651 |
| **Fraud rate** | **0.579%** | **0.386%** | **0.521%** |
| Time range | 2019-01-01 → 2020-06-21 | 2020-06-21 → 2020-12-31 | 2 years |
| Cards (`cc_num`) | 983 | 924 | 999 |
| Merchants | 693 | 693 | 693 |
| Categories | 14 | 14 | 14 |
| Amount range | 1.00 – 28,948.90 | 1.00 – 22,768.11 | |
| Null values | 0 | 0 | |
| Duplicate `trans_num` | 0 | 0 | |

The two Kaggle files are **consecutive time periods**, not a random split. We combine them and make our own time-based split (see section 7).

## 5. Schema

23 columns. The first, unnamed column is a saved row index and is dropped on load.

| Column | Type (pandas 3) | Meaning | Use |
|---|---|---|---|
| `trans_date_trans_time` | str → datetime | Transaction timestamp (timezone not documented) | Time features, splitting |
| `cc_num` | int64 | Card number (synthetic) | Grouping key only. Hash before storing anywhere |
| `merchant` | str | Merchant name | Candidate feature |
| `category` | str | Merchant category (14 values) | Feature |
| `amt` | float64 | Transaction amount | Feature |
| `first`, `last` | str | Cardholder name | **Do not use** (PII-type field) |
| `gender` | str | Cardholder gender | Protected attribute. **Not used as a feature**; fairness checks only |
| `street`, `city`, `state`, `zip` | str / int | Cardholder address | Mostly **do not use**; `state` possibly for analysis |
| `lat`, `long` | float64 | Cardholder location | Distance feature |
| `city_pop` | int64 | Population of cardholder's city | Candidate feature |
| `job` | str | Cardholder job | Candidate feature (review for proxy bias) |
| `dob` | str | Date of birth | Age at transaction time (age is a protected attribute in some jurisdictions; review) |
| `trans_num` | str | Unique transaction ID | ID only, never a feature |
| `unix_time` | int64 | Epoch seconds, **shifted** (see Known issues) | **Do not use** |
| `merch_lat`, `merch_long` | float64 | Merchant location | Distance feature |
| `is_fraud` | int64 | **Label**: 1 = fraud, 0 = legit | Target |

Schema rules are enforced by [`src/fraud/data/validate.py`](../src/fraud/data/validate.py).

## 6. Known issues, biases and limitations

**It is synthetic data.** Treat every result as "how well we model the simulator", not "how well we would catch real fraud".

| # | Issue | Evidence | Impact |
|---|---|---|---|
| K1 | **Fraud is generated from a few fixed simulator profiles**, so patterns are sharper than in real life | Fraud is almost only at 22:00–03:59 (Step 1.3). No fraud above $1,376.04 in the whole dataset | Models will look much better than they would on real data. Don't present scores as real-world performance |
| K2 | **Far too many cards are affected by fraud** | 762 of 983 cards (78%) in the train period have at least one fraud | Card-level fraud history is unrealistic. Real fraud touches a small share of cards |
| K3 | **Each card is defrauded in one burst only** | Fraud cards in the test period never had fraud in the train period (0 of 93) | "Card had fraud before" is useless as a feature, and target-encoding `cc_num` would only memorise |
| K4 | **Fraud rate drifts over time and is seasonal** | Monthly rate ranges from 1.04% (2019-02) to 0.18% (2020-12). December volume roughly doubles | Validation and test rates are lower than train (0.44%, 0.33% vs 0.58%), so thresholds tuned on train will be miscalibrated |
| K5 | **`unix_time` is shifted by ~7 years** | `unix_time` minus timestamp is −2,557 to −2,556 days (it decodes to 2012–2013) | Never use it. Use `trans_date_trans_time` |
| K6 | **Every merchant name starts with `fraud_`** | 100% of rows | Generator artefact, **not** a label leak. Strip the prefix if `merchant` is used |
| K7 | **US-only, 999 cardholders, 693 merchants** | 51 states (incl. DC) | Doesn't represent international or cross-border fraud, or large populations |
| K8 | **The same cardholders appear throughout** | 908 of 914 test-period cards also appear in train | Fine for a time split, but the test set doesn't measure new-customer (cold-start) performance |
| K9 | **Timezone not documented** | — | Hour-of-day features assume a consistent local time |
| K10 | **Labels are perfect and immediate** | Simulator output | Real labels arrive weeks later (chargebacks) and are noisy. This dataset can't show label delay |
| K11 | **Gender split is uneven** | F 54.8% / M 45.2% | Check model behaviour across groups before any claims of fairness |

## 7. Splits used in this project

Created by `python -m fraud.data.split` → `data/interim/{train,valid,test}.parquet` (git-ignored).

| Split | Rows | Share | From | To | Fraud | Fraud rate | Cards |
|---|---|---|---|---|---|---|---|
| train | 1,296,675 | 70% | 2019-01-01 00:00:18 | 2020-06-21 12:13:37 | 7,506 | 0.579% | 983 |
| valid | 277,859 | 15% | 2020-06-21 12:14:25 | 2020-10-03 00:58:23 | 1,221 | 0.439% | 919 |
| test | 277,860 | 15% | 2020-10-03 00:59:48 | 2020-12-31 23:59:34 | 924 | 0.333% | 914 |

The train split happens to equal `fraudTrain.csv` exactly, because the Kaggle files were already a 70/30 time split. See [`leakage_checklist.md`](leakage_checklist.md).

## 8. Handling rules

- `data/` is git-ignored. Only the `.gitkeep` placeholders are tracked.
- Raw files in `data/raw/` are **never modified**. Derived data goes to `data/interim/` or `data/processed/`.
- Treat names, addresses, DOB and card numbers like real PII. Don't print them in notebooks or logs, and don't use names, street addresses or `trans_num` as features.
