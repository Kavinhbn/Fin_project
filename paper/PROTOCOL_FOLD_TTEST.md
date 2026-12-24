# Protocol: group statistics and paired-samples t-test for the department paper (written before scoring)

Date: 2026-12-24. Script: `scripts/evaluate_fold_ttest.py`.

The department format reports Group 1 and Group 2 with N, mean, standard deviation and variance of the dependent variable, and a paired-samples t-test. Our primary analysis remains the paired bootstrap of `reports/paired_comparison.json`; this is a second, conventional presentation of the same models.

## Groups

- **Group 1 (conventional):** logistic regression, one per disease, strict inputs, as in `models/train.py`, fitted on 2005-2016.
- **Group 2 (proposed):** the shipped strict classifier-chain cascade (`models/artifacts/strict/bundle.joblib`).
- **Also reported:** independent XGBoost (same inputs and settings, no chain), so the tie with the cascade stays visible.

## Samples

- The 5,525 adults of 2017-18 are split into 30 disjoint folds: stratified by CVD so every fold has cases, shuffled with seed 42.
- Each fold gives one macro AUROC (mean over diabetes, hypertension and CVD) per model.
- Folds are disjoint, so the 30 values are independent samples of the fixed models' performance. Pairs share a fold.

## Test (fixed now)

- **Dependent variable:** macro AUROC per fold. **Independent variable:** the method.
- **Primary:** paired-samples t-test, Group 2 minus Group 1, two-tailed, alpha 0.05, df = 29.
- **Secondary:** cascade minus independent XGBoost, same test; we expect no significant difference.
- Group statistics (N, mean, SD, variance), mean difference, its SD, standard error, 95% CI, t, df and p are all reported, whatever the result.
- 2017-18 is the held-out cycle of the main analysis, used here only to present results already obtained, with no choice made from them.
