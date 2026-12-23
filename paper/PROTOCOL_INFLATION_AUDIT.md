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

## Result (Colab, full run, 2026-12-23, `reports/inflation_audit_20261223_144011.json`)

The honest reference reproduces the shipped headline exactly (macro 0.856), which checks the script.

| Scenario | Macro AUROC | Diabetes | Hypertension | CVD | Accuracy | "Always healthy" accuracy |
|---|---|---|---|---|---|---|
| S0 honest | 0.856 | 0.874 | 0.844 | 0.851 | 0.830 | 0.734 |
| S1 label-defining inputs | 0.911 | 0.968 | 0.914 | 0.851 | 0.885 | 0.734 |
| S2 consequence inputs | 0.873 | 0.880 | 0.851 | 0.886 | 0.836 | 0.734 |
| S3 random split | 0.866 | 0.888 | 0.847 | 0.864 | 0.844 | 0.764 |
| S4 SMOTE before split | 0.947 | 0.973 | 0.886 | 0.982 | 0.884 | 0.500 |
| S5 best of 8 on test | 0.857 | 0.874 | 0.844 | 0.854 | 0.830 | 0.734 |
| ALL shortcuts | **0.973** | 0.994 | 0.938 | 0.987 | 0.923 | 0.500 |

Paired differences from S0 (same test rows):
- S1: +0.055 [+0.051, +0.059].
- S2: +0.017 [+0.014, +0.019]. CVD alone goes up +0.035, from chest pain and cholesterol-treatment questions.
- S5: +0.001 [+0.000, +0.002].

S3 and S4 use different test rows (no pairing):
- S3 adds +0.010.
- S4 adds +0.091 over S0. CVD reaches 0.982 because synthetic copies of training patients sit in the test set.

What it shows:
- Biggest inflators: oversampling before the split (+0.09) and label-defining inputs (+0.055).
- Consequence-of-care inputs add +0.017 overall (+0.035 for CVD); a random split adds +0.010.
- Choosing the best model on the test set adds only +0.001 here, because tuned XGBoost was already the best.
- Stacked, the same data reach 0.973 AUROC and 92% "accuracy", against 0.856 honest.
- "Accuracy" misleads on its own: the honest model's 0.830 compares with 0.734 for always answering "healthy".
