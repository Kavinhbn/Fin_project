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

## Result (2026-12-24, `reports/fold_ttest_20261224_072948.json`)

| Group | N | Mean macro AUROC | SD | Variance |
|---|---|---|---|---|
| Group 1, logistic regression | 30 | 0.8368 | 0.0221 | 0.000488 |
| Group 2, cascade | 30 | 0.8566 | 0.0207 | 0.000429 |
| Independent XGBoost | 30 | 0.8561 | 0.0212 | 0.000450 |

- **Primary, Group 2 minus Group 1:** mean +0.0198 (SD 0.0090, SE 0.0016, 95% CI +0.0164 to +0.0232), t = 12.03, df = 29, p < 0.001; higher in 30 of 30 folds.
- **Secondary, cascade minus XGBoost:** mean +0.0004 (95% CI -0.0007 to +0.0015), t = 0.81, p = 0.43; no significant difference, as expected.
