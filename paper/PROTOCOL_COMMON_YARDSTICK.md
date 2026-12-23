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
