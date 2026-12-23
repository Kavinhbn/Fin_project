# Protocol: how much do common shortcuts inflate the score? (written before scoring)

Date: 2026-12-23. Script: `scripts/colab_inflation_audit.py` (Google Colab, public NHANES 2005-2018 only, never KNHANES).

## Question

Published NHANES models report 0.90 to 0.99 without new data. On OUR data, how much does each common shortcut add to the score, while nothing truly improves?

## Honest reference (S0)

- One XGBoost per disease with the shipped hyper-parameters (`reports/best_params.json`).
- Strict inputs: no glucose or HbA1c for diabetes, no blood pressure for hypertension.
- Trained on 2005-2016, scored on 2017-18.
- 2017-18 is a comparison set here, not an untouched test.

## Shortcuts, each applied alone on top of S0

| Id | Shortcut | Exactly what changes |
|---|---|---|
| S1 | Inputs that define the label | "Full" inputs: diabetes sees glucose and HbA1c, hypertension sees blood pressure |
| S2 | Inputs that are consequences of care or disease | Adds "ever told high cholesterol" (BPQ080) and "told to take cholesterol medicine" (BPQ090D), plus chest pain ever (CDQ001) and short of breath on stairs (CDQ010) from the cardiovascular questionnaire (age 40+). If the CDQ files cannot be downloaded, S2 runs without them and says so |
| S3 | Random split instead of later years | 2005-2018 pooled, random 80/20 split (seed 42) |
| S4 | Synthetic oversampling before the split | Pooled 2005-2018, median imputation and SMOTE on ALL rows per disease (to 50/50), then a random 80/20 split. Copies close to training rows land in the test set |
| S5 | Picking the best of many models on the test set | 8 models (logistic regression, random forest, extra trees, XGBoost with 5 settings); for each disease, keep whichever scores highest on the test data |
| ALL | Everything stacked | S1 + S2 inputs, S4 data handling, S5 selection |

## Reported for every scenario (none dropped)

- Macro AUROC and per-disease AUROC, each with a 500-resample bootstrap interval.
- For S1, S2 and S5, which share S0's test rows: the paired difference from S0 with its interval.
- **Accuracy** at a 0.5 cut, next to the accuracy of always answering "healthy" on the same test rows. This shows why "accuracy" alone misleads.

## What this is and is not

- None of these models is adopted. The shipped model is unchanged.
- The numbers show inflation, not achievement, and must be written up that way.
- `--quick` numbers are not reportable.
- No pass/fail rule applies. The result is the table itself, reported in full.
