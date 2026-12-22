# Credit Default Radar — Loan Default Prediction with AI Credit Notes

A lender receives a loan application. **How likely is this applicant to default, why, and what should the lender do?**

Credit Default Radar answers all three. A LightGBM model estimates the probability of default, SHAP explains which factors drove it, and an LLM turns the result into a short credit note a loan officer can read in seconds. The full pipeline is served through a FastAPI endpoint.

> **Core principle:** the model decides, the LLM only explains. The probability, risk band, action and reasons are all fixed before the LLM is called. The LLM can't change a decision or add a reason.

---

## Results at a Glance

| | |
|---|---|
| Main model | LightGBM, without the lender's own grade and interest rate |
| AUC / Gini / KS | **0.91 / 0.82 / 0.65** |
| Calibration | Mean predicted score 22%, matching the actual default rate |
| Decision | Three risk bands (approve / review / decline) set from lending costs |
| Explanations | SHAP drivers checked against EDA findings |
| Output | Probability, band, top reasons and an LLM credit note, via API |

---
## What I Built

1. **Cleaned the data** (32,581 → 32,409 applications) with each decision justified, and kept missing employment as a signal rather than hiding it.
2. **Ran lender-focused EDA** around four questions (can they repay, have they repaid, what's the loan for, what did the lender think) and found a sharp default cliff at 30% loan-to-income that the lender's own grade misses.
3. **Built and compared three models** (logistic regression, random forest, LightGBM), tested for leakage from the lender's grade and rate, and chose LightGBM without them.
4. **Calibrated the scores** so the predicted probability of default matches the real default rate.
5. **Set decision rules from expected-loss costs** (a bad loan costs ~6× a lost customer) and mapped scores into approve / review / decline bands.
6. **Explained every prediction with SHAP**, and checked the drivers made financial sense against the EDA.
7. **Generated AI credit notes** with an LLM that can only explain the model's reasons, never invent its own. Seven failure types were found in testing and fixed.
8. **Served the pipeline through FastAPI**, which returns the probability, band, reasons and note for any applicant.
   
## Business Problem

Lending errors are not equal. Approving an applicant who defaults loses most of the principal. Rejecting an applicant who would have repaid loses the interest income and the customer. A useful credit model has to do more than rank applicants: it needs a decision rule that reflects this cost asymmetry, and explanations a loan officer can trust and act on.

## Data

- **Source:** [Credit Risk Dataset (laotse) on Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset). The data is not included in this repo.
- **Size:** 32,581 applications, 12 columns (32,409 after cleaning); default rate 21.9%
- **Target:** `loan_status` (1 = default)
- **Features:** applicant profile (age, income, home ownership, employment length), loan details (purpose, amount, interest rate, loan-to-income), credit history (past default on file, credit history length), and the lender's loan grade

---

## 1. Data Cleaning

| Issue | Decision | Reason |
|---|---|---|
| 165 exact duplicates | Dropped | Repeated records overweight those applicants |
| Unrealistic ages | Kept age ≤ 95 | Removes impossible values while keeping plausible older applicants |
| Unrealistic employment length | Kept ≤ 50 years | Longer careers aren't credible |
| Extreme incomes (up to ~$2M) | Kept | Rare but plausible, not errors |
| Missing employment length (887) | Added an `emp_missing` flag, filled after the split | Missingness was informative: 32% vs 22% default |
| Missing interest rate (3,094) | Filled after the split with the training median per grade | Not informative; rates are set by grade |

All fill values were computed on the training set only and then applied to the test set, so the test set never influenced them.

---

## 2. EDA — Key Findings

The analysis was built around four lender questions: **Can they repay? Have they repaid before? What is the loan for? What did the lender already think?**

1. **Loan burden has a sharp cliff at 30% of income.** Default jumps from about 22% to 69% once a loan exceeds 30% of annual income. A "reject above 30%" rule would still miss 62% of defaulters.
2. **Income matters independently of burden.** Default falls from 43% in the lowest income group to 9% in the highest, and crossing 30% burden raises risk in every income group.
3. **A past default doubles risk** (18% vs 38%), but 62% of past defaulters repaid this time. It works best as a review flag, not an automatic rejection.
4. **The lender's grade ignores burden.** Grade A applicants above 30% burden default at 59%, worse than low-burden grade D (51%), yet pay the lowest rate.
5. **Loan purpose risk goes unpriced.** Default ranges from 15% (venture) to 29% (debt consolidation), yet every purpose is charged about 11%.
6. **Missing employment details signal low income, not extra risk.** The group's median income is $36K vs $56K, and the default gap mostly disappears within income bands.

**Conclusion:** every signal catches part of the risk and misses the rest, so the next step combines them in a model.

---

## 3. Modelling

**Feature preparation**
- Home ownership and loan intent one-hot encoded (baselines: mortgage and debt consolidation); grade mapped A=0 to G=6; past default mapped Y=1, N=0
- EDA band columns not used as features: they repeat the raw columns, and LightGBM finds the 30% cliff by splitting on the raw ratio
- Stratified 80/20 split keeping the 21.9% default rate in both halves

**Leakage test on the lender's own verdict**

Loan grade and interest rate are the lender's existing risk judgement, and the rate is set from the grade. The model is meant to help *set* the grade, so using it as an input would be circular.

| Model | Grade & rate | Test AUC |
|---|---|---|
| Logistic regression | with | 0.865 |
| Logistic regression | without | 0.808 |
| Random forest | without | 0.883 |
| **LightGBM** | **without** | **0.912** |
| LightGBM | with | 0.951 |

**LightGBM without the grade was chosen.** Its 0.912 is what the model finds on its own, the part that can improve the grade rather than copy it.
- It beats logistic regression because tree splits capture the 30% cliff and the low-income × high-burden interaction, which a straight slope can't.
- It overfits far less than the random forest: train 0.939 vs test 0.912, against the forest's 0.999 vs 0.883.
- Default hyperparameters were kept, because the train–test gap was small. The time went into the decision rules instead.

**Evaluation**
- **AUC 0.912:** the chance a random defaulter is ranked riskier than a random good customer
- **Gini 0.82:** AUC rescaled so random = 0 and perfect = 1; the standard credit-team measure
- **KS 0.65:** the largest gap between defaulters caught and good customers wrongly flagged (above 0.40 is generally good)

**Calibration**

`class_weight="balanced"` inflated scores: the mean prediction was 35% against a 22% actual default rate. Isotonic calibration (5-fold) brought the mean to 22% with AUC essentially unchanged (0.910). This matters because the credit note shows a probability to a loan officer, and that number should mean what it says.

---

## 4. Decision Rules

**Cost assumption:** on a $10,000 loan with 30% recovered, a default costs about **$7,000**. A rejected good customer costs about **$1,100** in lost interest (~11% rate, one year). A bad loan therefore costs about six times a lost customer.

Expected cost was computed for cut-offs from 0.05 to 0.90. The minimum fell at 0.15, close to the theoretical optimum of 1,100 / (1,100 + 7,000) ≈ 0.14, which is what calibrated scores should give. Because the cost curve is flat between 0.10 and 0.20, moving to 0.20 keeps roughly 400 more good customers for about 6% more expected loss.

| Band | Score | Actual default rate | Action |
|---|---|---|---|
| Low | below 0.15 | ~4% | Approve |
| Medium | 0.15 – 0.25 | ~20% | Manual review (0.20 is the default lean: below it start from approve, above it start from decline) |
| High | above 0.25 | ~64% | Decline |

The bands are built from the applicant's own data, without the lender's grade, and checked against actual outcomes. A bigger credit team could run a wider middle band.

---

## 5. Explainability (SHAP)

`TreeExplainer` was built on the LightGBM model. The calibrated wrapper holds five models behind an isotonic curve, so it has no single tree to read. Isotonic calibration is monotonic, which means it changes scores without changing their order, so the drivers hold for the calibrated scores too. SHAP values are in **log-odds** and are read for direction and relative size only.

**Global drivers** (mean |SHAP|): loan-to-income 0.78, income 0.68, renting 0.42, owning 0.33, past default 0.32. These match EDA findings 1 and 2.

**Rankings investigated, not just accepted:**
- `emp_missing` ranks near last: only ~3% of applicants have it, and it mostly proxies low income, which is already in the model.
- Credit history length is near zero: length says nothing about how the history went, and the past-default flag carries that signal.
- Renting ranks third because mortgage is the baseline: renters are compared with applicants already vetted by another lender.
- Venture ranks highest among purposes despite the lowest default rate: mean |SHAP| measures size, not direction, and venture pushes risk down strongly.

**Individual explanations** (one per band, the same applicants used to test the credit note):
- **Low:** low burden is the biggest push down, and it outweighs a modest income.
- **Medium:** a past default is the biggest push up, offset by an 11% burden. Neither auto-approve nor auto-decline.
- **High:** burden is the biggest push up, at 32% loan-to-income, just past the 30% cliff.

---

## 6. AI Credit Note

**`build_packet()`** assembles everything the LLM is allowed to see for one applicant: the calibrated probability, the band and action, and the top risk-increasing and risk-reducing SHAP factors (|push| > 0.1) with the applicant's actual value for each.

**`feature_meanings`** is a hand-written dictionary giving an approved one-line meaning for each of the 16 features, grounded in the EDA. The LLM may explain factors only from these meanings, which makes "the LLM doesn't invent reasons" an enforced rule. Yes/no features are worded neutrally ("whether the applicant rents"), so a meaning is never read as a fact about the applicant.

**Model:** Groq `openai/gpt-oss-120b` at temperature 0, so the same applicant always gets the same note.

**Output:** a verdict line (band, probability, action), main concerns, factors in the applicant's favour, and for medium risk, a specific next check for the officer.

**Failures found in testing across all three bands, and the fixes:**

| Failure | Fix |
|---|---|
| Called a risk-increasing factor an "offset" | Merged values and contributions; rule that the sign sets the direction |
| Invented reasons ("stable housing situation") | Meanings-only rule with the `feature_meanings` dictionary |
| Claimed a purpose was "low-risk" without basis | Meanings-only rule enforced in the prompt |
| Said the applicant rents when they didn't | Yes/no meanings reworded as "whether…" |
| Printed raw column names and `= True` | Rule requiring plain-English feature names |
| Repeated the action twice | Duplicate closing line removed from the format |
| Called a large factor "modest" | Rule to rank factors by absolute size |

Testing only the low-risk applicant would have hidden most of these.

---

## 7. API (FastAPI)

One endpoint takes an applicant's details and returns the probability, risk band, top reasons and credit note. It's a thin wrapper around the same pipeline function used in the notebooks, so scoring uses exactly the preprocessing the model was trained with.

---

## Scoring Pipeline

```
Applicant details
   → same feature preparation (saved fill values and encodings)
   → LightGBM + isotonic calibration → probability of default
   → band cut-offs → risk band + action
   → SHAP → top risk-increasing and risk-reducing factors
   → feature_meanings → plain-language facts
   → LLM (temperature 0) → credit note
   → response: probability, band, reasons, note
```

## How a Lender Would Use It

A loan officer submits an application and gets back a probability, a band and a short note. Low-risk applications move quickly, high-risk ones are declined with stated reasons, and the officer's time goes to the medium band, where judgement matters most.

---

## Limitations

- The data is simulated, so some patterns may reflect how it was generated rather than real borrower behaviour.
- "Default" isn't defined in the source; real lenders typically use 90+ days past due.
- The recovery rate, loan size and tenure in the cost model are assumptions, not data.
- Loan-to-income uses annual income with no tenure, so it's a rough affordability measure, not EMI-to-income (FOIR).
- No date column, so no out-of-time validation was possible.
- About 10% of interest rates were filled from grade medians, so part of the rate's signal is circular.
- The LLM is constrained, not infallible. It can still word something badly, but it sits outside the decision path, so the band and action are unaffected.

## What I'd Add With Real Data

- Repayment history and days past due (DPD) on existing loans
- Bounced EMIs and salary credit regularity from bank statements
- Recent bureau enquiries (credit hunger)
- Drift monitoring after deployment (e.g. PSI on score distributions)

---

## Tech Stack

Python · pandas · scikit-learn · LightGBM · SHAP · Groq (gpt-oss-120b) · FastAPI

---

**Author:** Anugraha Jayakumar · MSc Economics
[LinkedIn](https://www.linkedin.com/in/anugraha-jayakumar-9b751424b) · [Portfolio](https://anugrahaj.github.io/)
