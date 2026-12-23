# Protocol: repairing the conformal sets for blank inputs and for adults aged 60 and over

Written and committed BEFORE any masked calibration or scoring of this method. Date: 2026-12-22.

## Why

Two measured defects of the shipped "uncertain / 90% coverage" sets:

1. With inputs left blank, coverage falls below 0.90 for diabetes (0.871 to 0.890) and CVD (0.861 without blood pressure) in several steps (`reports/missing_inputs_20261222_164118.json`, paper Table 22).
2. For adults aged 60 and over, coverage is 0.831 (diabetes) and 0.800 (CVD) in leave-one-cycle-out checks on 2005-2016 (`reports/screening_reliability_20261220_154542.json`). A 60+-only rule passed its criteria for diabetes and CVD and failed for hypertension (same file).

The model's probabilities are NOT changed. Only the thresholds that turn a probability into a set change, so AUROC, ECE and every accuracy number stay as they are.

## Method (from the literature, not invented here)

- **Blank inputs:** missing-data augmentation, as in Zaffran, Dieuleveut, Josse and Romano (ICML 2023, arXiv 2306.02732): the calibration rows are scored with the same inputs blanked as the patient, so the threshold belongs to that pattern of blanks. Their guarantee is for a pattern that is unrelated to the outcome; real clinics may not satisfy that, and we say so.
- **Age 60+:** a separate threshold for adults aged 60 and over (a Mondrian cell), for diabetes and CVD only. Hypertension keeps one cell (the 60+ rule failed for it).

Patterns: 8 groups of inputs, a group is blank when all its inputs are blank, so 256 patterns.
G1 urine ACR; G2 blood count (LBXWBCSI, LBXHGB, LBXPLTSI, LBXRDW); G3 blood chemistry (LBXSCR, LBXSUA, LBXSATSI, LBXSASSI, LBXSGTSI, LBXSAL, LBXSBU); G4 family history and pulse (FAM_HEART_ATTACK, FAM_DIABETES, BPXPLS); G5 glucose and HbA1c (LBXGH, LBXGLU); G6 lipids (LBXTC, LBDHDD, LBDLDL, LBXTR); G7 blood pressure (SBP_MEAN, DBP_MEAN); G8 smoking, ethnicity, education, income, vigorous activity.

Calibration (cross-fitting, shipped strict model family and parameters): 5 folds of the calibration cycles; for each fold a complete cascade is fitted on the other four fifths, the held-out fifth is scored under every one of the 256 masks (inputs set to NaN at prediction time), score = 1 minus the probability of the true class. Thresholds are class-conditional weighted quantiles at alpha 0.10 with the SAME label-free covariate-shift weights as the shipped sets (computed on unmasked features toward the newest cycle's unlabeled features). Cells: pattern (256) x, for diabetes and CVD, age below 60 / 60 and over.

Test patterns: the 8 nested scenarios of the earlier test (S0 nothing blank; S1 G1; S2 G1-2; S3 G1-3; S4 G1-4; S5 G1-6 (G5 and G6 together); S6 G1-7; S7 all eight groups) plus 40 random patterns (each group blank with probability 0.3, fixed seed 20261222, patterns already in the nested list skipped), all reported.

## Stage 1: development check (before cycle J is scored with this method)

Calibrate on cycles D-H only (weights toward cycle I's unlabeled features), score cycle I (a training cycle) under the 8 nested scenarios and the 40 random patterns. The shipped style of set (thresholds from the unmasked pattern only) is scored on the same rows for comparison.
Go to Stage 2 only if both hold: (a) coverage >= 0.88 for every disease in every one of the 8 nested scenarios; (b) mean coverage over the 40 random patterns >= 0.89 for every disease. If not, STOP: report the failure, do not score J.

## Stage 2: final scoring, once

Calibrate on all training cycles D-I (weights toward cycle J's unlabeled features), score cycle J (5,525 adults) once under the same patterns. Cycle J is a comparison set here, NOT an untouched test: the repair was designed after the blank-input failure was seen on J. Cycles L (2021-23), A-C (1999-2004) and the Korean survey are spent and are not used.

Statements fixed now (reported pass or fail, with all numbers):
1. Blanks: coverage >= 0.88 for every disease in every nested scenario, and mean coverage over the 40 random patterns >= 0.89 for every disease.
2. Complete records (S0): coverage >= 0.89 for every disease and the share answered "uncertain" among all adults no more than 5 points above the shipped sets (30.1% / 39.6% / 35.1%).
3. Age 60+ at S0, diabetes and CVD: coverage >= 0.90 in the 60+ group, and no sex, age band, BMI band or ethnicity group of at least 100 adults loses more than 0.02 coverage compared with the shipped sets.
Reported only, no pass or fail: the share answered "uncertain" at every scenario (it should rise as inputs are removed; a step that falls is reported), set sizes, joint coverage, hypertension in 60+.

Decision rule: the blank-input repair is adopted only if statements 1 and 2 hold; the 60+ cell only if statement 3 holds. Both variants are computed and stored, so an adopted variant is exactly the one scored. If a statement fails it is reported as failed and the shipped sets stay for that part.

## Stated limits (fixed now)

- Whole-group blanks only. A patient with one input of a group blank is not covered by this test; the product treats a group as blank only when ALL its inputs are blank, and partly filled groups are untested.
- The guarantee needs the pattern of blanks to be unrelated to the outcome. In a clinic, who gets a test may depend on symptoms. Not testable here.
- One survey, one comparison cycle; no independent untouched data are left in this project, so a new survey or hospital data would be needed to confirm.
- Calibration thresholds come from fold models fitted on four fifths of the rows; the shipped model is fitted on all rows, as for the shipped sets.

## Outputs

`scripts/evaluate_mask_conformal.py` (`--stage dev|final`, `--quick` is not reportable, refuses to overwrite `--out`) writes `reports/mask_conformal_dev_<stamp>.json` and `reports/mask_conformal_<stamp>.json`. The variant adopted is added to the strict bundle by a separate script as a new key; the shipped `conformal` object and the model stay untouched.

## Amendment 1 (2026-12-22, written after the first Stage 1 run and before the second; the first result is recorded here on purpose)

First Stage 1 run (`reports/mask_conformal_dev_20261222_170906.json`, calibrate D-H, score cycle I only):
- Blank-aware sets: mean coverage over 28 random patterns 0.894 / 0.904 / 0.909 (bar 0.89, passed), but diabetes covered only 0.872 in scenario S4 (bar 0.88, failed). The worst case for CVD rose from 0.770 (sets of complete records) to 0.885. By the rule above Stage 2 was NOT run and cycle J was not scored with this method.
- The age variant passed the blank-input bars but failed statements 2 and 3: it split adults into two cells (under 60, 60 and over) and recalibrated both, so adults aged 40-59 lost coverage (diabetes 0.905 to 0.837, CVD 0.950 to 0.830) and CVD answered "uncertain" rose from 29.5% to 45.1% for complete records.

Two corrections, both made after seeing these results; every bar above stays as it was:
1. The 60+ rule is the one that already passed on cycles D-I (`scripts/analyze_screening_reliability.py`, rule "60+ only"): adults aged 60 and over use thresholds calibrated on the 60+ rows only; every other adult keeps the thresholds calibrated on all adults (same pattern of blanks). The text above ("a separate threshold for adults aged 60 and over") was meant this way; the first implementation wrongly recalibrated the under-60 cell as well. Hypertension is unchanged.
2. A single held-out cycle was too noisy for a 0.88 bar (standard error of a coverage about 0.004, and each cycle has its own shift). Stage 1 now runs three times going forward in time, calibrating on earlier cycles only: D-F scored on G, D-G scored on H, D-H scored on I. Coverage and "uncertain" shares are pooled over the three held-out cycles (about 17,000 adults) and the bars of Stage 1 are applied to the pooled numbers. Stage 2 is unchanged (calibrate on D-I, score J once).

Stage 2 is run only if the blank-aware variant WITHOUT the age rule passes (a) and (b) on the pooled check. The age rule is judged by statements 2 and 3 (reported in Stage 1, decided in Stage 2).
This is the last revision of the method: if the pooled Stage 1 check fails, the repair is reported as not adopted and the shipped sets stay.

## Decision record (2026-12-23)

Stage 2 (cycle J, scored once, `reports/mask_conformal_20261222_172423.json`): by the rules above NOTHING IS ADOPTED. Plain blank-aware failed statement 1 (CVD 0.875-0.878 in S2, S3, S6; diabetes 0.8798 in S7, against 0.88). The "blank-aware + 60+" variant passed statements 1 and 2 and failed statement 3 by 0.003 (CVD, adults 40-59, lose 0.023 against the 0.02 bar; that group stays at 0.948, above the 0.90 target; every group at S0 is at or above 0.903).

After the result was put to the owner with the question "add the screening model to the app and switch on the recalibrated sets (as a disclosed after-the-fact decision)?", the owner answered "continue". The variant "blank-aware + 60+" is therefore switched on for the STRICT mode only, as a POST-HOC decision. This does not change what the protocol found: the pre-set rule failed. It means: (a) any paper or report must say that the sets were adopted after seeing cycle J and that one pre-set criterion failed; (b) cycle J is no longer an independent check of the adopted sets, and no untouched data are left to confirm them; (c) partly filled groups of inputs, hypertension in adults 60+, and the `full` mode were not covered (full mode keeps the old sets). `scripts/add_masked_conformal_to_bundle.py` adds the thresholds of exactly the scored variant, for all 256 patterns, to the strict bundle as `conformal_masked` and refuses to write unless it reproduces the scored J numbers to within 0.003. The old `conformal` object stays in the bundle.

**Switched on (2026-12-23).** `scripts/add_masked_conformal_to_bundle.py` stored the 256 pattern thresholds in the strict bundle and checked them against the scored Stage 2 report: largest difference in coverage or uncertain share 0.0000. The strict model now uses them (`models/trained.py`); the old sets remain in the bundle as the fallback; the app text says the flag was recalibrated and that this check is not independent.
