# Protocol: published recipes on one common yardstick (written before scoring)

Date: 2026-12-23. Script: `scripts/colab_yardstick.py` (Google Colab, public NHANES only, never KNHANES).

## Question

Each paper in our lineage (`paper/LITERATURE_LINEAGE.md`) reports its own AUROC on its own test. Re-built on ONE common test, how far apart are they really, and how far is ours from each?

## Common yardstick

- Train on NHANES 2005-2016 adults; score on 2017-18 adults. 2017-18 is a comparison set, not untouched.
- Labels: our labels for every recipe, so differences come from inputs and methods only.
- Undiagnosed diabetes: adults of 2017-18 who do not know they have diabetes, with the same rule as the screening model.
- No recipe is tuned on 2017-18.

## Recipes

These are re-implementations from what each paper reports. They are not exact replications; deviations are listed.

| Id | From | Inputs (our column names) | Model | Diseases |
|---|---|---|---|---|
| YU | Yu et al. 2010 | family history of diabetes, age, race/ethnicity, weight, height, waist, BMI, told high blood pressure | RBF support vector machine (median imputation, scaling), trained on a stratified random 12,000 of the training adults (SVM cost) | Diabetes |
| DINH-NOLAB | Dinh et al. 2019 | age, sex, race, education, income, weight, height, waist, leg length, BMI, systolic and diastolic BP, pulse, smoking, vigorous activity, family history (diabetes, heart attack), alcohol (12+ drinks a year) | XGBoost, library defaults, training down-sampled to balance (as in the paper) | Diabetes, CVD |
| DINH-LAB | Dinh et al. 2019 | DINH-NOLAB plus lipids, chemistry panel, blood count, urine albumin/creatinine; no glucose and no HbA1c (the paper had no plasma glucose; HbA1c not stated) | same | Diabetes, CVD |
| KN-4 | KNHANES 2023 (Sci Rep) | sex, age, resting pulse, waist | XGBoost defaults (ML family not given in the abstract) and logistic regression | Undiagnosed diabetes (trained on non-knowers) |
| KN-7 | KNHANES 2023 | sex, age, waist, family history of diabetes, told high blood pressure, alcohol, smoking | same | Undiagnosed diabetes |
| TRI-MTL | TriScreen-MTL 2026 | their 31 routine inputs: age, BMI, waist, BP, pulse, cholesterol, HDL, albumin, total protein, BUN, uric acid, ALT, AST, ALP, GGT, bilirubin, calcium, phosphorus, iron, bicarbonate, chloride, potassium, sodium, WBC, haemoglobin, MCV, RDW, platelets, sex, smoking | Shared-bottom network (128-64), three heads (diabetes, CKD as an auxiliary task, CVD); median imputation + missing indicators + scaling; Adam; early stopping on 10% of training; 5-seed average | Diabetes, CVD |
| TRI-XGB | same inputs | XGBoost, shipped hyper-parameters, one per disease | Separates the effect of inputs from the effect of the architecture | Diabetes, CVD |
| OURS | shipped strict cascade (and the shipped screening model for undiagnosed diabetes) | our 27 strict inputs | as shipped | all |

Known deviations, stated now:
- Alcohol was not asked the same way in 2017-18, so it is blank there.
- TriScreen's smoking is three-level; ours is ever/never.
- TriScreen's chemistry extras for 2017-18 are not converted to the earlier analyzer scale; only our own inputs are.
- CKD = eGFR below 60 (CKD-EPI 2021, race-free) or urine albumin/creatinine of 30 or more.
- If torch cannot be installed, TRI-MTL is shown as NOT RUN and is never silently dropped.

## Reported (nothing dropped, no adoption)

- AUROC per recipe and disease with a 1,000-resample bootstrap interval.
- Paired difference OURS minus recipe on the same rows.
- Each paper's own published number beside it, with its source.
- Undiagnosed diabetes: KN-4, KN-7, our main model and our screening model on the same 2017-18 non-knowers.
- `--quick` numbers are not reportable.

## Amendment 1 (2026-12-23, before any number was produced)

- The first Colab run stopped while loading the committed model bundle: it was saved with different (newer) pandas/scikit-learn versions than Colab provides.
- No result was computed.
- The shipped model (and, for the yardstick, the screening model) is now refitted on 2005-2016 with the identical recipe of `models/package.py` / `models/package_screening.py`.
- Nothing else changes.

## Result (Colab, full run, 2026-12-23, `reports/yardstick_20261223_172949.json`)

The refitted shipped design reproduces the published strict numbers (0.874 / 0.843 / 0.852).

| Recipe (re-implemented) | Diabetes | CVD | Published by the paper |
|---|---|---|---|
| Ours | 0.874 | 0.852 | |
| Yu 2010 SVM | 0.741 (ours +0.133 [+0.118, +0.149]) | - | 0.835 |
| Dinh 2019, no lab | 0.810 (+0.064 [+0.053, +0.073]) | 0.803 (+0.048 [+0.037, +0.059]) | 0.862 / 0.830 |
| Dinh 2019, lab | 0.853 (+0.021 [+0.015, +0.026]) | 0.829 (+0.023 [+0.016, +0.030]) | 0.957 / 0.838 |
| TriScreen-MTL network | 0.845 (+0.029 [+0.020, +0.038]) | 0.838 (+0.014 [+0.006, +0.022]) | 0.875 / 0.836 (2021-23) |
| XGBoost on TriScreen's inputs | 0.843 (+0.031 [+0.022, +0.038]) | 0.834 (+0.018 [+0.011, +0.025]) | - |

Undiagnosed diabetes (2017-18 adults without a known diagnosis: 4,583 adults, 225 cases):

| Model | AUROC |
|---|---|
| Our screening model | 0.841 |
| Our main model | 0.824 |
| Korean 4-input (XGBoost / logistic) | 0.713 / 0.726 |
| Korean 7-input (XGBoost / logistic) | 0.717 / 0.720 |

Our screening model minus each Korean recipe: +0.115 to +0.128, all intervals above zero.

What it shows:
- On one common test, every published recipe scores below its own published number for diabetes: Dinh's lab model falls from 0.957 to 0.853, Yu's from 0.835 to 0.741. For CVD the multitask network matches its reported value (0.838 vs 0.836). Ours is higher than each, with paired intervals above zero.
- XGBoost on TriScreen's inputs is our own variant, not a published method; the published recipes are four, from three studies.
- Correction (2026-12-24): an earlier version of this note said "every published recipe" without the diabetes qualifier.
- TriScreen's network and plain XGBoost on the same inputs score alike (0.845 vs 0.843; 0.838 vs 0.834). The architecture adds about nothing again; the difference from ours comes from inputs.

Caveats:
- Recipes are re-implementations from what each paper reports, not exact replications.
- Our model was tuned and its inputs chosen on 2005-2016, while the recipes use library defaults. This favours ours.
- 2017-18 is a comparison set.
- The Korean recipes were built for Korea and are tested here on US adults.
