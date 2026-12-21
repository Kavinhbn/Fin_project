# Protocol: scoring the frozen pipeline once on NHANES 1999-2004 (cycles A, B, C)

Written 2026-12-21, **before any model has been scored on cycles A-C**. Commit and push this file before running
`scripts/evaluate_earlier_cycles.py --target ABC`, so the repository history shows the plan came first.

## What was looked at before this protocol was written
- **Availability:** that CDC publishes each component for 1999-2000, 2001-2002 and 2003-2004, and the column names inside each downloaded file.
- **Counts and prevalence (label-free in the sense that no model was involved):** adults 20 and older with all three labels: A 4,794,
  B 5,307, C 4,976 (pooled 15,077). Unweighted label prevalence, diabetes / hypertension / CVD: A 12.7% / 40.7% / 11.6%, B 12.5% / 39.2% / 12.0%,
  C 13.6% / 43.0% / 13.8%; cycle J 21.1% / 46.0% / 12.5%.
- **Input distributions:** share missing and median of each of the 27 inputs per cycle (A, B, C, D, I, J) and each input's median shift between
  A-C and D-I as a fraction of the D-I interquartile range. Among the 27 inputs the largest shifts were education (-0.50), RDW (-0.38),
  triglycerides (+0.23) and platelets (+0.20); every other input shifted by 0.17 or less. Of the label-defining measurements, fasting glucose
  shifted by -0.21 and HbA1c by -0.14 (median 5.4 in A-C against 5.5 in D-I).
- **CDC documentation pages** (read through a fetch tool; verbatim quotes only where stated): serum chemistry LAB18 (1999-2000), L40_B
  (2001-2002; the text on this page was only partly verbatim, so the statement about it below rests on CDC's 2003-2004 page and on the medians),
  L40_C (2003-2004); HbA1c LAB10, L10_B, L10_C; blood count L25_C; urine L16_C; cholesterol and HDL LAB13, L13_B, L13_C.
- **No model score, no AUROC, no coverage** was computed on cycles A-C. The pipeline code is exercised on cycle J (already used in the paper) with
  `--target J`, which never downloads or reads cycles A-C, and by unit tests (synthetic frames; one test on the real files checks only counts, strata and a creatinine median).

## Purpose
Test, on data that took no part in training, tuning, input selection or any design decision, and from an **earlier era** of the same survey,
whether the paper's accuracy claims hold:
1. the classifier-chain cascade is more accurate than logistic regression and random forest (the PICO result on cycle J and cycle L);
2. the extended inputs (blood chemistry, blood count, urine albumin) raise accuracy over the original inputs.

It is a **robustness test across eras, not a forecast**: the models are trained on 2005-2016 and scored on 1999-2004. It is **not** a test of
whether accuracy "increased"; a lower, equal or higher result than cycle J is reported as found. It is not external validation in another
country or health system, and the paper must not call it that.

## Data
- Cycles A-C = NHANES 1999-2000, 2001-2002, 2003-2004, adults 20 and older, same label definitions as the paper (`data_preprocessing/labels.py`),
  built by `scripts/evaluate_earlier_cycles.py` from CDC's public files.
- Training = cycles D-I (2005-2016), exactly as the shipped bundles. **Cycle J is not used for training** in the primary analysis; it is scored
  with the same code as a reference.
- Analysed three ways: **pooled A-C (primary)**, and each of A, B, C alone (secondary, fewer resamples).

## Harmonisation rules (fixed now; each rests on a CDC page or on a label-free check)
| Item | Rule | Source |
|---|---|---|
| Component files | 1999-2000 files carry no suffix and some have other stems: glycohemoglobin `LAB10`, glucose `LAB10AM`, cholesterol and HDL `LAB13`, triglycerides and LDL `LAB13AM`, chemistry `LAB18`, blood count `LAB25`, urine albumin/creatinine `LAB16`; 2001-2002 `L10_B`, `L10AM_B`, `L13_B`, `L13AM_B`, `L40_B`, `L25_B`, `L16_B`; 2003-2004 `L10_C`, ... `L16_C`; questionnaires and examinations keep their usual names with the suffix | file names probed at CDC |
| HDL | Same quantity under another name: `LBDHDL` (1999-2002) and `LBXHDD` (2003-2004) are used as `LBDHDD`. CDC documents a method change (heparin-Mn precipitation for most 1999-2002 samples, direct immunoassay from 2003) and cautions about HDL trends for 1999-2008; no equation is printed, so none is applied and a variant without HDL is run | LAB13, L13_B, L13_C |
| Creatinine | 2001-2002 names it `LBDSCR`; used as `LBXSCR`. **Cycle A only:** CDC states that a correction "is highly recommended": standard creatinine = 1.013 x NHANES creatinine + 0.147 (mg/dL), applied. 2003-2004: CDC states no correction is necessary. 2001-2002: no correction (CDC's 2003-2004 page; the cycle-B median is 0.90, equal to cycles C and D). The corrected cycle-A median is 0.856 | LAB18, L40_C |
| Other chemistry (uric acid, ALT, AST, GGT, albumin, BUN) | No bridging equation is printed on any of the pages read, so none is applied | LAB18, L40_B, L40_C |
| HbA1c | Instrument changed (Primus CLC330 in 1999-2004, Tosoh from 2005); CDC withdrew its cross-over regression as an over-correction, so **no adjustment is applied**. HbA1c is not one of the 27 inputs: it enters the models through the label-defining measurements each disease head may see, and it helps define the diabetes label, so a variant cannot remove it. Its median shift is reported | LAB10, L10_B, L10_C |
| Blood count, urine | CDC reports no equipment or method change within 1999-2004 and prints no equation; none is applied | L25_C, L16_C |
| Urine albumin/creatinine ratio | `URDACT` is not published for these cycles; derived as 100 x `URXUMA` / `URXUCR`, the same formula already used for cycles D-E | L16_C |
| Inputs that do not exist | `FAM_HEART_ATTACK`, `FAM_DIABETES` (family-history questions, first asked in 2005) and `VIGOROUS_ACTIVITY` (`PAQ605`) are entirely missing in A-C. They are **not** imputed or replaced by another question | MCQ, PAQ files |
| Survey design | Exam weight `WTMEC2YR`, strata and PSU as published; strata are made unique per cycle (+100 per cycle) so the pooled design bootstrap never merges strata of different cycles | DEMO files |

No other adjustment will be invented if inputs still look shifted after these steps; any remaining shift is reported and covered by the variants
below.

## Input sets (fixed now)
| Name | Inputs | Role |
|---|---|---|
| FULL | all 27 production inputs (3 are empty in A-C) | what the shipped app does when the optional fields are unavailable |
| **V1 matched** | FULL minus the 3 inputs never asked before 2005 (24) | **primary** |
| V2 comparable | V1 minus HDL and creatinine (22), the two inputs whose measurement CDC documents as changed | sensitivity to measurement changes |
| ORIGINAL | the 11 original inputs that exist in A-C | for claim 2 |

All models use the hyper-parameters in `reports/best_params.json` (tuned on training cycles for the three diseases) and fixed seeds. The scoring
code is the frozen code of `scripts/evaluate_untouched_cycle.py` (cycle-L protocol), re-used unchanged, so both tests are scored identically.

## Analyses, in order of importance (all reported, whatever they show)
1. **Claim 1, primary:** paired bootstrap (same resamples, 1,000) of macro AUROC on pooled A-C, cascade V1 minus logistic regression V1, and
   minus random forest V1; also minus independent XGBoost (expected to be about zero, as on cycles J and L).
2. **Claim 2, primary:** cascade V1 minus cascade ORIGINAL, same method.
3. The same comparisons for A, B and C alone (300 resamples each).
4. Cascade FULL minus V1 (the cost of empty inputs); V1 minus V2 (the value of HDL and creatinine).
5. Calibration on A-C: calibration-in-the-large, ECE and Brier for cascade V1, without any recalibration.
6. Conformal sets on A-C (alpha 0.1): plain calibration and calibration re-weighted toward A-C from its unlabelled inputs, per label, joint, and
   the share left uncertain.
7. Survey-weighted macro AUROC (exam weight, Rao-Wu bootstrap) for cascade V1 and logistic regression V1.
8. Complete-exam sensitivity: the same paired comparisons restricted to adults with a measured BMI, a measured HbA1c or glucose, and a measured
   blood pressure.

## Decision rules
- A claim **repeats** if the paired 95% interval on pooled A-C excludes zero in the same direction as on cycle J **and** the point estimate has
  that sign in each of A, B and C alone. If the interval includes zero, or any single cycle has the opposite sign, the claim is reported as
  **not shown in the earlier era**, whatever the pooled estimate.
- Absolute AUROC may differ from cycle J (different era, population, instruments); this is reported, not corrected.
- If a result is unfavourable it stays in the paper.

## Not allowed after seeing cycles A-C results
Changing hyper-parameters, inputs, labels, harmonisation rules, variants, metrics or the training cycles; dropping a variant; choosing among
variants by their A-C score; adding an adjustment because a result looks off. A new idea that comes from these results is future work and needs a
new untouched dataset. Cycles A-C are then spent.

## Known limits of this test (state them in the paper)
- Three inputs are structurally absent, so V1 measures a 24-input model, not the 27-input production model.
- HbA1c, HDL and creatinine were measured differently; HbA1c cannot be removed and helps define the diabetes label, so a shift in it moves
  both the inputs and the labels. V2 isolates HDL and creatinine only.
- Self-reported CVD, as in the training cycles; cross-sectional labels.
- Same survey, same country, same sampling design: this is not a test in another population.
- Three cycles are three more samples, not proof of general validity.
- Cycles A and B pre-date the 2005 questionnaire and lab changes that the models never saw; any drop may reflect those changes as well as the era.
