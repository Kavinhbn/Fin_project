# Protocol: what the shipped model does when inputs are left blank

Written 2026-12-22, **before any masked prediction has been scored**. Commit and push this file before running
`scripts/evaluate_missing_inputs.py`, so the repository history shows the plan came first.

## Why
The product lets a clinician leave most inputs blank (15 of the inputs are optional, and in practice blood tests are often missing). The paper shows that
*adding* inputs raises accuracy (Table 3), but that compares models trained with and without them. It does not say what the **shipped** model does
when it is given a form with blanks. Two things could go wrong without anyone noticing: accuracy could fall below what a trivial rule achieves, and the
"uncertain" answers and the 90% coverage guarantee, which were calibrated on full records, might not react to the missing information.

## What was looked at before this protocol was written
- The bundle layout (`models/package.py`: cascade, conformal sets, thresholds, background rows), the input lists (`data_preprocessing/features.py`) and
  the arm names of `reports/input_ablation.json`.
- Cycle J results with all inputs present (already in `reports/metrics.json` and the paper): strict macro AUROC 0.856, conformal coverage
  0.908 / 0.917 / 0.940.
- **No masked prediction was scored, no AUROC, coverage or abstention rate was computed with any input removed.**

## Data and model
- Model: the **shipped strict-mode bundle** (`models/artifacts/strict/bundle.joblib`), unchanged. No refitting, no recalibration.
- Adults: cycle J (2017-18), the same 5,525 test adults as Table 1. J is a **comparison set** here, not an untouched test: it has been used in earlier
  tables, and nothing in this analysis is used to choose, tune or change anything in the model.
- Method: inputs are set to missing (NaN) **at prediction time only**, for every adult, as a clinic form with blanks would be. The model handles NaN natively.

## Scenarios (nested: each removes more than the one before)
| # | Scenario | Inputs set to missing (cumulative) |
|---|---|---|
| S0 | All inputs | none |
| S1 | no urine test | ACR |
| S2 | + no blood count | WBC, haemoglobin, platelets, RDW |
| S3 | + no blood chemistry | creatinine, uric acid, ALT, AST, GGT, albumin, BUN |
| S4 | + no family history or pulse | FAM_HEART_ATTACK, FAM_DIABETES, BPXPLS (leaves the 16 original inputs and glucose, HbA1c, BP) |
| S5 | + no blood glucose, HbA1c, cholesterol or triglycerides | LBXGH, LBXGLU, LBXTC, LBDHDD, LBDLDL, LBXTR |
| S6 | + no blood pressure | SBP_MEAN, DBP_MEAN (leaves age, sex, BMI, smoking, race/ethnicity, education, income, activity) |
| S7 | age, sex and BMI only | everything except RIDAGEYR, SEX_MALE, BMXBMI |

Reference lines (not scenarios): a logistic regression trained on age + sex + BMI (macro AUROC 0.789 on J, `reports/baselines_positioning_20261221_162940.json`),
and the model trained on the original inputs only (strict macro AUROC 0.824, `reports/input_ablation.json`).

## What is computed, per scenario
- AUROC for each disease and macro, with 95% percentile intervals from 1,000 paired bootstrap resamples of the 5,525 adults (the same resamples for every
  scenario) and the paired difference from S0.
- Expected calibration error per disease (10 equal-width bins), and mean predicted risk against observed prevalence.
- With the shipped conformal sets: coverage per disease, and the share of adults answered "uncertain" per disease.

## Statements fixed now (each reported as found; none changes the model)
1. **Floor.** If the macro AUROC of any scenario is below the age + sex + BMI regression (0.789), the paper says the shipped model misuses blanks.
   Expected: S7 is close to that line (it is the same information) and S0-S6 lie above it.
2. **Order.** Along S0 to S7 the macro AUROC does not rise by more than 0.002 from one scenario to the next (a rise means a removed input was hurting).
3. **Abstention reacts.** For each disease the "uncertain" share does not fall by more than 0.5 percentage points from one scenario to the next.
4. **Coverage under blanks.** Reported only. **Expectation stated before scoring: coverage will fall below 0.90 in the heavier scenarios**, because the sets
   were calibrated on full records. If so, this is a limitation to write down. Any fix (for example calibrating separately by which inputs are
   present) needs its own protocol, would be developed on training cycles 2005-2016 only, and would be scored on J once.

## What this is not
It is not a test of a model trained without the inputs (Table 3 does that), not external validation, and not evidence about real clinics, whose
missingness is not random removal of whole groups.

## Outputs
`reports/missing_inputs_<timestamp>.json` (refuses to overwrite). A report from `--quick` is not reportable. Paper tables and numbers are generated from
the report by `scripts/make_paper_assets.py`; the wording is checked by `verify_claims()` in `scripts/build_paper_docx.py`.
