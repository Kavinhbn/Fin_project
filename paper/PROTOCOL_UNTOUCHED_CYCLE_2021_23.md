# Protocol: scoring the frozen pipeline once on NHANES 2021-2023 (cycle L)

Written 2026-12-18, **before any model has been scored on cycle L**. Commit and push this file before running
`scripts/evaluate_untouched_cycle.py --target L`, so the repository history shows the plan came first.

## What was looked at before this protocol was written
Data availability: which files and columns exist in the 2021-2023 download, their fill rates, the value codes of a few questionnaire items,
CDC's codebook pages, and the median of one lab column (to confirm units). **No model score, no AUROC and no coverage** was computed on
cycle L. After the first version of this protocol, a label-free data check (`--check-data-only`) printed label prevalence by cycle, the share
missing and the median of each input; that is what led to Amendment 1 below. The pipeline code is exercised on cycle J (already used in the
paper) with `--target J`, which never reads cycle L.

## Purpose
Test, on data that took no part in training, tuning, input selection or any design decision, whether the paper's two accuracy claims
repeat:
1. the classifier-chain cascade is more accurate than logistic regression and random forest (the PICO result on cycle J);
2. the extended inputs (blood chemistry, blood count, urine albumin) raise accuracy over the original inputs.

It is **not** a test of whether accuracy "increased"; a lower, equal or higher result than cycle J is reported as found.

## Data
- Cycle L = NHANES August 2021 to August 2023, adults 20 and older, same label definitions as the paper (`data_preprocessing/labels.py`),
  built by `scripts/evaluate_untouched_cycle.py` from CDC's public files.
- Training = cycles D-I (2005-2016), exactly as the shipped bundles. **Cycle J is not used for training** in the primary analysis.
- Cycle J is scored with the same code as a reference, so L can be compared with J.

## Harmonisation rules (fixed now; label-free; each rests on a CDC page)
| Item | Rule | Source |
|---|---|---|
| Blood pressure | Mean of the three oscillometric readings (`BPXOSY1-3`, `BPXODI1-3`), as for cycle J | BPXO_L codebook |
| Pulse (`BPXPLS`) | Mean of `BPXOPLS1-3` (oscillometric); a different measurement from earlier cycles, so a variant without it is also run | BPXO_L codebook |
| Triglycerides (`LBXTR`) | = `LBXTLG` (mg/dL). CDC notes the triglyceride assay changed, with no bridging equation seen; a variant without it is also run | TRIGLY_L codebook |
| LDL (`LBDLDL`) | Friedewald LDL as before; it is calculated from triglycerides, so it is dropped in the same variant | TRIGLY_L codebook |
| BP medication | `BPQ040A` is not in cycle L; `BPQ150` ("taking high blood pressure medication") is used in its place. Medication is only asked of people who answered yes to "ever told high blood pressure", so the label should be unchanged; this is checked on the earlier cycles before scoring | BPQ_L codebook |
| Chemistry panel | Cycle L was run on a Roche Cobas 8000 (cycle J: Cobas 6000). CDC's own rule: adjust unless both slope and intercept of the bridging regression are non-significant. ALT, GGT and BUN meet that rule and are converted to the Cobas 6000 scale with CDC's printed equations (6000 = a + b x 8000): ALT -1.529 + 1.035x, GGT 0.9735 + 0.9444x, BUN 0.09386 + 1.021x. Creatinine, uric acid, AST and albumin: "Adjustment Not Recommended", left unchanged. The cycle-J conversion to the earlier analyzer scale (`COBAS_TO_EARLIER`) is then applied to all seven, as for cycle J | BIOPRO_L codebook |
| Inputs that no longer exist | `FAM_HEART_ATTACK`, `FAM_DIABETES` (MCQ300A/C dropped) and `VIGOROUS_ACTIVITY` (PAQ605 dropped) are all missing in cycle L. They are **not** imputed or replaced by another question | MCQ_L, PAQ_L codebooks |

No other adjustment will be invented if inputs still look shifted after these steps; any remaining shift is reported and covered by the
variants below.

## Input sets (fixed now)
| Name | Inputs | Role |
|---|---|---|
| FULL | all 27 production inputs (3 are empty in L) | stress test: what the shipped app does when the optional fields are unavailable |
| **V1 matched** | FULL minus the 3 that no longer exist (24) | **primary** |
| V2 comparable | V1 minus triglycerides, LDL, pulse (21) | sensitivity to measurement changes |
| ORIGINAL | the 11 original inputs that exist in L | for claim 2 |

All models use the hyper-parameters in `reports/best_params.json` (tuned on training cycles for the three diseases) and fixed seeds.

## Analyses, in order of importance (all reported, whatever they show)
1. **Claim 1, primary:** paired bootstrap (same resamples, 1,000) of macro AUROC on cycle L, cascade V1 minus logistic regression V1, and minus
   random forest V1; also minus independent XGBoost (expected to be about zero, as on cycle J).
2. **Claim 2, primary:** cascade V1 minus cascade ORIGINAL, same method.
3. Cascade FULL minus V1 (the cost of empty inputs); V1 minus V2 (the value of the changed measurements).
4. Calibration on L: calibration-in-the-large, ECE and Brier for cascade V1, without any recalibration.
5. Conformal sets on L (alpha 0.1): plain calibration and calibration re-weighted toward L from its unlabelled inputs, per label, joint, and the
   share left uncertain.
6. Survey-weighted macro AUROC (exam weight, Rao-Wu bootstrap) for cascade V1 and logistic regression V1 on L.
7. **Complete-exam sensitivity (Amendment 1):** the same paired comparisons restricted to adults with a measured BMI, a measured HbA1c or
   glucose, and a measured blood pressure, for both cycles J and L. Reported next to the primary result, never instead of it.

## Decision rules
- A claim **repeats** if its paired 95% interval excludes zero in the same direction as on cycle J. If the interval includes zero, the claim is
  reported as **not shown on cycle L**, whatever the point estimate.
- Absolute AUROC may differ from cycle J (different population, post-pandemic sample, changed measurements); this is reported, not corrected.
- If a result is unfavourable it stays in the paper.

## Not allowed after seeing cycle L results
Changing hyper-parameters, inputs, labels, harmonisation rules, variants, metrics or the training cycles; dropping a variant; choosing among
variants by their cycle-L score. A new idea that comes from the cycle-L results is future work and needs a new untouched cycle.

## What may happen afterwards
Once the cycle-L results are written down, the deployed model may be retrained on cycles D-L to use all the data. That model has no untouched
test, and the paper must say so.

## Amendment log
**Amendment 1 (2026-12-18, before any model was scored on cycle L).** The label-free data check showed that all 7,809 adults in cycle L carry an
exam weight, but only 6,064 have a body-measures record and about 30% lack the chemistry panel, against 7-12% missing in cycle J. Diabetes and
hypertension labels use measured HbA1c/glucose and blood pressure, so more undiagnosed cases are labelled negative in L than in J (label
prevalence in L is lower for diabetes, 17.6% versus 21.1%, and for hypertension, 42.6% versus 46.0%). The primary analysis keeps the paper's
definition (no exclusions); analysis 7 is added as the declared sensitivity analysis. Also confirmed by the check: in cycles D-J, 0 of 39,492
adults reported BP medication without "ever told high BP", so replacing `BPQ040A` by `BPQ150` cannot change the hypertension label.

## Known limits of this test (state them in the paper)
- Three inputs are structurally absent in L; V1 therefore measures a 24-input model, not the 27-input production model.
- Triglyceride, LDL and pulse measurements changed; V2 isolates that.
- Self-reported CVD, as in the training cycles; cross-sectional labels.
- Cycle L has much more missing exam data than earlier cycles (see Amendment 1), which adds label noise and shifts the inputs.
- One further cycle is one more sample, not proof of general validity.
- Weights for blood analytes should be the phlebotomy weight (CDC); the exam weight is used here for consistency with the earlier weighted check.
