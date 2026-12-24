# Protocol: comparison models tuned with the same budget as XGBoost (outside review, M5)

Date: 2026-12-24. Written and committed **before** any tuned comparator is scored. Script: `scripts/colab_tuned_comparators.py` (Google Colab, public NHANES files only; never KNHANES).

## Why

The outside review (paper/OUTSIDE_REVIEW_2026-12-24.md, M5) found the comparison tilted toward the proposed model:
- XGBoost was tuned with 20 TPE trials.
- Logistic regression used the default penalty (C = 1), median imputation, no missing-value indicators and no curved terms.
- Random forest, LightGBM and CatBoost used fixed settings.

This test asks whether Group 2 still beats Group 1 when Group 1 is a properly built logistic regression, and how the other models compare when they get the same tuning budget.

## Design

**Data:**
- Training: NHANES 2005-2016 (cycles D-I), adults 20+, the paper's labels and strict inputs.
- Primary test: 2017-18 (cycle J). It has been used before (see the paper), so this is **not an untouched test**.
- Secondary test: 2021-23 (cycle L). It was scored once for its own protocol and is reused here for evaluation only. No model, input, label or cut-off change is made from it.

**Reference (Group 2):** the shipped strict cascade, refitted in Colab with the shipped hyper-parameters (`reports/best_params.json`), exactly as in `models/package.py`. On cycle L, the same cascade without the three inputs that L does not collect (V1, as in `scripts/evaluate_untouched_cycle.py`).

**Tuned comparators** (each tuned on 2005-2016 only; the same budget as XGBoost):
- The objective is the mean 3-fold stratified cross-validated AUROC over the three diseases, with 20 TPE trials and seed 42.
- One parameter set is shared by the three diseases, as for XGBoost.

| Model | What is tuned | Fixed parts |
|---|---|---|
| Logistic regression, tuned | C on a log scale (1e-3 to 1e2), number of spline knots (3 to 7) | Median imputation **with missing-value indicators**; one-hot ethnicity; cubic splines on continuous inputs; scaling; L2 penalty; no isotonic step (as in the paper) |
| Random forest | number of trees, minimum leaf size, share of features per split, maximum depth | Median imputation; isotonic calibration (as in the paper) |
| LightGBM | number of trees, learning rate, number of leaves, minimum child samples, row and column sampling | Native missing values; isotonic calibration |
| CatBoost | iterations, depth, learning rate, L2 leaf penalty | Native missing values; isotonic calibration |

The paper's untuned logistic regression is refitted too, as a check that the script reproduces the paper (macro about 0.836 on J).

**Measures:**
- AUROC per disease and macro (the mean of the three) on J.
- The paired bootstrap difference, cascade minus each model: 1,000 resamples of adults, seed 42, the same draws for all models.
- Mean ECE.
- On L: macro AUROC and the paired difference, cascade V1 minus tuned logistic regression V1. The latter uses the hyper-parameters tuned on the full inputs, with the three absent inputs removed.

## Statements fixed now

1. **Primary.** On J, cascade minus tuned logistic regression (macro AUROC): the claim "Group 2 is better than Group 1" holds against a tuned logistic regression if the paired 95% CI is above zero.
2. **Secondary.** On L, the same for cascade V1 minus tuned logistic regression V1.
3. **Reported only.** Cascade minus tuned random forest, LightGBM and CatBoost on J, per disease and macro.

## Decision rule

- Nothing in the model or the app changes, whatever the result.
- The paper reports the numbers as found. If statement 1 fails, the paper says that Group 2 is **not** better than a tuned logistic regression, and its headline is changed to match.
- `--quick` runs are code tests and are not reportable. A comparator that fails to install or run is shown as NOT RUN, never dropped silently.
