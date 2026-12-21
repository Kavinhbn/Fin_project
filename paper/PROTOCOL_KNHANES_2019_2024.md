# Protocol: scoring a reduced model once on the Korea National Health and Nutrition Examination Survey (KNHANES) 2019-2021 and 2024

Written 2026-12-21, **before any model has been scored on KNHANES** and before the script that does it exists. Commit and push this file before
running that script on KNHANES data, so the repository history shows the plan came first.

## What was looked at before this protocol was written
- **Availability, nothing else, for nine files** (survey years 2009, 2011, 2016, 2019, 2020, 2021, 2022, 2023, 2024; the basic "ALL" SAS file of each):
  which variable names exist, and per year how many adults (20+) have a value for each candidate variable. Result that fixes the choice of years
  (below): the stroke, heart-attack and angina questions are absent from the 2022 and 2023 files; urine albumin is absent from 2016 and earlier
  files except 2011; HbA1c is almost entirely missing in 2009.
- **Value codes of the disease questions**, to decode them, because the SAS files carry format names but not the code tables and the official user
  guide has not been read. For 2021 (adults 20+): the count of each code of the doctor-diagnosis answers, a cross-tabulation of the hypertension
  answer against KDCA's own blood-pressure category (`HE_HP`), of the diabetes answer against KDCA's own glycaemic category (`HE_DM_HbA1c`), mean
  systolic pressure and mean HbA1c by those categories, and the mean age by hypertension answer. This is how "0 = no, 1 = yes, 8 = not applicable,
  9 = don't know" was inferred (every doctor-diagnosed diabetic is in KDCA's diabetes category; mean systolic pressure rises 107, 126, 133 mmHg across
  the three blood-pressure categories). The official code tables still have to be checked by the author against the KDCA user guide.
- **Medians of the laboratory variables and a few counts, for 2019, 2020, 2021 and 2024** (adults 20+): median of cholesterol, HDL, triglycerides,
  creatinine, uric acid, AST, ALT, urea nitrogen, white cells, platelets, haemoglobin, urine albumin, urine creatinine, HbA1c and fasting glucose,
  to confirm the units (all in the ranges of NHANES); number of adults fasting under 8 hours (150-200 per year, all of whom still have a glucose
  value); number of adults with directly measured LDL (about 700-850 per year in 2019-2021, almost everyone in 2024); the age of adults whose answer
  to the stroke / heart-attack question is code 9 (median 58-71, older than average); the number of strata and PSUs.
- **No model score, no AUROC, no coverage, and no prevalence of the three study labels** was computed on KNHANES. The pipeline code is exercised on
  NHANES cycle J (already used in the paper) with a dry-run mode that never reads KNHANES, and by unit tests on synthetic frames.

## Purpose
Test, in a **different country** (South Korea; different population, health system, laboratory and questionnaire), whether the paper's main
claims hold when the model sees only the inputs that both surveys measure the same way:
1. the classifier-chain cascade discriminates better than logistic regression and random forest (the PICO result on NHANES cycles J and L);
2. the conformal sets, calibrated on NHANES and re-weighted toward the new population from its unlabelled inputs, reach their 0.90 coverage.

It is **not a replication of the production model**. The production model uses 27 inputs; ten of them are not measured the same way in KNHANES, so
the model scored here is a **reduced model** (17 inputs, below) trained on NHANES and scored on KNHANES. The paper must say so wherever it reports
this test. The labels are rebuilt from Korean questionnaire answers and measurements and are close to, **not identical with**, the NHANES labels
(CVD in particular, below). The result may be lower, equal or higher than on NHANES; it is reported as found.

## Data
- KNHANES survey years **2019, 2020, 2021 and 2024**, adults 20 and older (age 80 is top-coded in both surveys), who have a positive health-interview-
  and-examination weight `wt_itvex`, and for whom all three labels can be determined by the same rule as in NHANES (one positive criterion makes
  the label 1; all self-report answers "no" and nothing positive makes it 0; otherwise the person is dropped).
- **Why these years:** they are the years among those obtained in which the same basic file holds the stroke, heart-attack and angina questions
  (needed for the CVD label), urine albumin and creatinine (needed for the ACR input), HbA1c, fasting glucose and the exam blood pressure. 2022 and
  2023 cannot give a CVD label in the files used. 2016 and earlier lack urine albumin. This is a choice made from availability alone.
- Analysed pooled (primary) and each year alone (secondary). Training = NHANES cycles D-I (2005-2016), exactly as the shipped bundles. NHANES cycle J
  is scored with the same reduced models as the reference; it takes no part in training.
- **Data governance:** the KNHANES files are used under the KDCA terms the author accepted when registering (analysis only, no disclosure of
  individual-level information). They stay in `data/raw_knhanes/` (git-ignored), are **not committed, uploaded or shared**, and the analysis runs on the
  author's own computer, not on a cloud notebook. Only aggregate results are written to `reports/`.

## Labels (fixed now)
| Label | NHANES rule (paper) | KNHANES rule (this test) |
|---|---|---|
| Diabetes | told by doctor, or HbA1c >= 6.5, or fasting glucose >= 126, or insulin / diabetes pills | `DE1_dg` = 1, or `HE_HbA1c` >= 6.5, or `HE_glu` >= 126 **with** fasting time `HE_fst` >= 8 h, or currently treated (`DE1_pt` = 1). Negative if `DE1_dg` = 0 and nothing positive. `DE1_dg` = 9 and nothing positive: dropped |
| Hypertension | told by doctor, or on BP medication, or mean SBP >= 140 or DBP >= 90 | `DI1_dg` = 1, or currently treated (`DI1_pt` = 1), or `HE_sbp` >= 140 or `HE_dbp` >= 90. Negative if `DI1_dg` = 0 and nothing positive |
| CVD | told heart failure, coronary heart disease, angina, heart attack or stroke | `DI3_dg` (stroke) = 1, `DI5_dg` (myocardial infarction) = 1 or `DI6_dg` (angina) = 1. Negative if all three = 0 and nothing positive; any 9 and nothing positive: dropped. **No heart-failure or "coronary heart disease" question exists in the file**, so this label is narrower than the NHANES one |

`HE_sbp` / `HE_dbp` are KDCA's mean of the second and third readings; NHANES uses the mean of all readings. Code 9 is read as "don't know" (not yes,
not no), the same treatment NHANES gets for its 7 and 9; because it falls mostly on older adults, dropping them lowers the share of older adults.

## Inputs (fixed now): the reduced model, 17 inputs
| Group | NHANES column | KNHANES source and rule |
|---|---|---|
| Demographics | `RIDAGEYR`, `SEX_MALE`, `BMXBMI` | `age`; `sex` (1 = male); `HE_BMI` |
| Lipids | `LBXTC`, `LBDHDD`, `LBXTR`, `LBDLDL` | `HE_chol`, `HE_HDL_st2` (KDCA's corrected HDL), `HE_TG`; LDL = **Friedewald**, `HE_chol` - `HE_HDL_st2` - `HE_TG`/5, missing if TG > 400, which is how NHANES defines `LBDLDL` (the directly measured LDL exists for only a subsample in 2019-2021). `HE_TG` and LDL are set missing if fasting time < 8 h, as NHANES measures them only in the fasting sample |
| Smoking | `SMOKER` | 1 if `BS1_1` = 2 (at least 5 packs = 100 cigarettes in life), 0 if `BS1_1` is 1 or 3, missing if 9 |
| Chemistry | `LBXSCR`, `LBXSUA`, `LBXSATSI`, `LBXSASSI`, `LBXSBU` | `HE_crea`, `HE_Uacid`, `HE_alt`, `HE_ast`, `HE_BUN` |
| Blood count | `LBXWBCSI`, `LBXHGB`, `LBXPLTSI` | `HE_WBC`, `HE_HB`, `HE_Bplt` |
| Urine | `ACR` | 100 x `HE_Ualb` (mg/L) / `HE_Ucrea` (mg/dL) = mg/g, the formula NHANES uses |
| Label-defining measurements (seen only by the heads they do not define, as in NHANES) | `LBXGH`, `LBXGLU`, `SBP_MEAN`, `DBP_MEAN` | `HE_HbA1c`; `HE_glu` (missing if fasting < 8 h); `HE_sbp`; `HE_dbp` |

**Left out of the reduced model** (no KNHANES counterpart with the same meaning): ethnicity (`RIDRETH1`, a single population), education (4 Korean
levels against 5 NHANES levels), family income (quartile against poverty-income ratio), vigorous activity, family history of heart attack and of
diabetes (KNHANES asks about parents' hypertension, ischaemic heart disease, stroke and diabetes, a different question), pulse (measured in a
subsample only), serum GGT, serum albumin and red-cell distribution width (not in the file). The reduced model is **retrained on NHANES D-I with
these 17 inputs**, with the hyper-parameters of `reports/best_params.json` (tuned for the 27-input model, not re-tuned). No bridging equation
between the laboratories exists, so **no analyser-scale conversion is applied** to KNHANES values; the medians are printed and the shifts are a
stated limit.

## Models and metrics (all fixed now)
Cascade (strict mode), logistic regression, random forest and independent XGBoost, all on the 17 inputs, plus a descriptive logistic regression on
age, sex and BMI alone. Scoring uses the frozen functions of `scripts/evaluate_untouched_cycle.py` (paired bootstrap on macro AUROC, Rao-Wu
design bootstrap, covariate-shift-re-weighted conformal sets), so this test is scored like the NHANES tests.

## Analyses, in order of importance (all reported, whatever they show)
1. **Claim 1, primary:** paired bootstrap (same resamples, 1,000) of macro AUROC on pooled KNHANES, cascade minus logistic regression, and minus
   random forest; also minus independent XGBoost (expected about zero, as on every NHANES cycle).
2. The same for each year alone (300 resamples each).
3. Per-label and macro AUROC with 95% intervals for every model, pooled and per year, next to the same reduced models on NHANES cycle J.
4. **Claim 2, primary:** conformal sets (alpha 0.1) built from NHANES D-I out-of-fold predictions: plain, and re-weighted toward KNHANES from its
   unlabelled inputs; per-label and joint coverage and the share left uncertain, pooled and per year.
5. Calibration of the cascade without recalibration: mean predicted against observed, ECE, Brier, per label.
6. Survey-weighted macro AUROC (`wt_itvex`, strata `kstrata` made unique per year, PSU `psu`, Rao-Wu bootstrap) for cascade and logistic regression.
7. Complete-exam sensitivity: the paired comparisons restricted to adults with a measured BMI, a measured HbA1c or glucose, and a measured BP.
8. Descriptive only: the age + sex + BMI regression against the cascade (no claim attaches to it).

## Decision rules
- **Claim 1 transfers to Korea** if the pooled paired 95% interval (cascade minus logistic regression, and separately minus random forest) excludes
  zero in the positive direction **and** the point estimate is positive in each of the four years. Otherwise the paper states "not shown in the
  Korean data" for that comparison, whatever the pooled point estimate.
- **Claim 2 transfers** if the re-weighted pooled coverage is at least 0.88 (within two points of the 0.90 target) for each of the three labels;
  otherwise the paper states that the coverage guarantee did not carry over. The plain-calibration coverage is reported next to it without a rule.
- **No pass or fail** for absolute AUROC or calibration: they are expected to differ from NHANES (other population, narrower CVD label, other
  analysers) and are reported as found, with the NHANES cycle-J value of the same reduced model beside them.
- An unfavourable result stays in the paper.

## Allowed before scoring, not after
A label-free data check (counts, label prevalence, missing share and median of every input against NHANES D-I and J) will be printed and read
before any model is scored. A **coding or unit error** found there may be fixed, and every such fix is recorded in an "Amendments" section appended
to this file and committed **before** scoring; no change may depend on a model score. After any model has been scored on KNHANES, none of the
following may change: inputs, label rules, years, hyper-parameters, models, metrics, decision rules; nothing may be dropped or chosen by its KNHANES
score. A new idea that comes from the results is future work. KNHANES 2019-2021 and 2024 are then spent for this purpose.

## Known limits of this test (state them in the paper)
- The model scored is the 17-input reduced model, not the 27-input production model; the paper must not present it as the production model's
  accuracy in Korea.
- The CVD label has no heart-failure or general coronary-disease question and is therefore narrower; labels are self-reported and cross-sectional;
  the antihypertensive and diabetes treatment items are Korean questions, not the NHANES medication items.
- Laboratory analysers and calibration differ between the two surveys and cannot be bridged; AUROC depends only on ranks, but calibration and the
  conformal sets depend on the values.
- A single country and a single national survey programme, four samples from the same sampling system: this is a test in a second population, not
  proof of general validity. 2020-2021 were collected during the COVID-19 period with reduced sampling, which may have changed who took part.
- Adults who did not answer the stroke / heart-attack / angina questions with a clear yes or no (code 9, mostly older) are dropped.
- Direction of selection is unknown for adults without an exam weight (a few percent in 2019-2021) and for fasting-time rules.
- The KDCA code tables have not been checked against the official guide (see above); the inferred codes agree with KDCA's own derived categories.
