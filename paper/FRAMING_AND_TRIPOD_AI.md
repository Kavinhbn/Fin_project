# Framing and TRIPOD+AI mapping (draft for the author)

Written 2026-12-18. Nothing here has been applied to `scripts/build_paper_docx.py` or the Word paper: the title looks like the
department's, so changing it is your decision. The statuses below are my reading of the repository and the `reports/*.json` files,
**not** of the paper's text, which I did not re-read. Check each "Covered" against the paper before you rely on it.

## 1. What the study is

A **diagnostic (detection) model**: from routine check-up values it estimates the probability that an adult **currently has**
diabetes, hypertension or cardiovascular disease. It is cross-sectional (predictors and outcomes come from the same NHANES visit), so it
does not forecast who will *develop* disease. Three facts make "prediction" an overstatement:

- Diabetes and hypertension labels use measured HbA1c/glucose and blood pressure plus medication and "told by a doctor". CVD (and lung) labels are self-reported.
- Creatinine, urine albumin, uric acid, WBC and haemoglobin partly reflect disease already present.
- There is no follow-up time.

## 2. Proposed wording (drop-in text)

**Title.** Keep the assigned title. If a subtitle is allowed: *"... Using Clinical and Demographic Data: a cross-sectional diagnostic-model
study on US NHANES 2005-2018"*. TRIPOD+AI item 1 asks the title to identify the study type, population and outcome, and the current title
names only the outcomes.

**Aim.** "The aim of the study is to develop and evaluate a model that estimates, from routine check-up values, the probability that an adult
currently has diabetes, hypertension or cardiovascular disease, to explain each estimate, and to say when it is too uncertain to answer."

**Abstract, conclusion sentence.** "On the held-out 2017-2018 cycle the classifier-chain model detected the three conditions with a macro AUROC of
0.856 (95% CI 0.850-0.863) in strict mode, more accurately than logistic regression and random forest (paired differences +0.020 and +0.010) but
no more accurately than independent boosted trees; the contribution lies in the direct-versus-mediated explanation, a rule-based note checker and
conformal abstention, not in accuracy."

**Limitations paragraph.**
"The model detects current disease from cross-sectional survey data; it does not predict future disease. Cardiovascular outcomes are self-reported.
Some inputs (creatinine, urine albumin) partly reflect disease already present. All data come from one survey; __[external check result: see
`colab_publication_checks.py`, check B]__. Performance was first estimated without survey weights; __[weighted result: check A]__. The conformal
re-weighting was adopted after plain calibration under-covered on the test cycle, so earlier cycles are its only independent evidence. The
direct/mediated split is a model decomposition, not a causal effect. The note checker is pattern-based: it does not catch paraphrased overclaims or
plainly wrong advice (0 of 400 such probes caught); __[clinician rating result]__. No clinician has validated the knowledge-graph notes."

**Words to avoid:** "predict risk of developing", "forecast", "early warning", "verified notes" without saying it is a rule-based check, "novel accuracy".

## 3. Claims ledger

| Claim | What the evidence supports | Source |
|---|---|---|
| Cascade beats logistic regression / random forest | Yes: +0.0202 (CI 0.0165-0.0242) / +0.0104 (0.0081-0.0129) macro AUROC, paired bootstrap, n = 5,525 | `reports/paired_comparison.json` |
| Cascade beats independent XGBoost / stacking | **No**: +0.0005 (-0.0003 to +0.0015) / -0.0001 (-0.0012 to +0.0011) | same |
| Accuracy gain over the first version | Yes, from added optional inputs (0.824 to 0.856), chosen on training cycles only | `reports/input_ablation.json`, `reports/input_selection_cv.json` |
| Diabetes AUROC 0.97 | Leakage (glucose/HbA1c define the label); report only next to strict mode | `reports/metrics.json` |
| Notes are "verified" | Only against the model output and the knowledge graph by rules: catches 3,716/3,716 defects it has rules for, 0/400 paraphrased overclaims and wrong-advice probes, 0/1,000 benign controls flagged (probes written by the authors); clinician rating pending | `reports/verifier_catch_v3_ext.json` (checked 2026-12-18) |
| Coverage 0.90 holds | Per label after re-weighting on 2017-18; joint coverage is lower; costs 30-40% abstention | `reports/conformal_shift.json` |
| Generalises | Untested beyond NHANES until check B; BRFSS is a reduced-input check, not a re-test of 0.856 | pending |
| Represents US adults | Unknown until check A | pending |
| Lung extension | Feasibility only: AUROC 0.768 (0.745-0.789) for emphysema/chronic bronchitis, not better than logistic regression; asthma 0.629 | `reports/lung_feasibility.json` |

## 4. TRIPOD+AI mapping

**Caveat on this table.** Item numbers and wording were taken from a model-written summary of the PMC page of Collins et al., *BMJ* 2024;385:e078378
(doi:10.1136/bmj-2023-078378; erratum *BMJ* 2024;385:q902), not from the checklist's own text. The requirements below are paraphrases. Download the
official checklist (and the 13-item TRIPOD+AI for Abstracts) and compare item by item before submitting.

Status: **Covered** = exists in the repo/reports; **Partly**; **Missing**; **State it** = not applicable, but say so explicitly.

| Item | Requirement (paraphrase) | Status | Where / what to do |
|---|---|---|---|
| 1 | Title names study type, population, outcome | Partly | Subtitle in section 2 |
| 2 | Abstract follows TRIPOD+AI for Abstracts | Missing | Check the 13 items against the abstract |
| 3a | Healthcare context, purpose, rationale, existing models | Covered | Literature review; `LITERATURE_REVIEW.md` |
| 3b | Target population, intended use, care pathway, users | Partly | Say: decision support for a physician during a check-up, never autonomous |
| 3c | Known health inequalities between groups | Missing | Add a short paragraph; subgroup results exist |
| 4 | Objectives; development, evaluation or both | Partly | Both; use the reframed aim |
| 5a | Data sources, rationale, representativeness | Partly | NHANES; representativeness needs check A |
| 5b | Dates of data collection | Covered | 2005-2018, seven 2-year cycles |
| 6a | Setting, number of centres | State it | US civilian non-institutionalised population, mobile exam centres |
| 6b | Eligibility | Covered | Adults 20+, all three labels determinable (39,492) |
| 6c | Treatments received and how handled | Missing | Medication answers are part of the diabetes and hypertension labels; say so |
| 7 | Data preparation, quality checks across groups | Partly | `data_preprocessing/nhanes.py`; Cobas-to-earlier-analyzer conversion; checks across groups are missing |
| 8a | Outcome definition, time horizon, consistency across groups | Partly | `data_preprocessing/labels.py`; time horizon: none (prevalent); consistency across groups: not done |
| 8b, 8c | Assessor qualifications, blinding of outcome assessment | State it | Self-report and standard measurement; no assessors |
| 9a | Choice of initial predictors | Covered | Leave-one-cycle-out selection, training cycles only |
| 9b | Predictor definitions and timing | Partly | State that predictors and outcomes are from the same visit |
| 9c | Predictor assessor qualifications | State it | Standard measurements |
| 10 | Sample size and whether sufficient | Missing | Add a sample-size justification (events per predictor: CVD about 3.7k events, 31 inputs) |
| 11 | Missing data | Covered | Native NaN in trees, median imputation in logistic regression; `quality_report` has missingness |
| 12a | Data partitioning | Covered | Train 2005-2016, test 2017-2018, out-of-fold for calibration |
| 12b | Predictor handling | Covered | Trees need none; logistic regression standardised |
| 12c | Model type, building steps, tuning, internal validation | Covered | Optuna, 5-fold out-of-fold; `reports/best_params.json` |
| 12d | Heterogeneity across clusters | Partly | Per-cycle checks exist; survey clusters not modelled (check A) |
| 12e | Performance measures | Covered | AUROC, AUPRC, Brier, ECE, F1, bootstrap CIs, paired bootstrap |
| 12f | Model updating | State it | None |
| 12g | How evaluation predictions were calculated | Covered | One fit, test cycle scored once |
| 13 | Class imbalance | Covered | Boruta+SMOTE compared; no gain |
| 14 | Fairness approach | Partly | Subgroup performance reported; no fairness criterion; ethnicity is an input, discuss |
| 15 | Output type, threshold rationale | Covered | Calibrated probabilities, F1-optimal cut, provisional risk bands, conformal sets |
| 16 | Differences between training and evaluation | Covered | 2017-18 analyzer change, alcohol input removed, older/sicker adults (covariate shift) |
| 17 | Ethics approval / waiver | Missing | One sentence: public de-identified NCHS data; confirm the wording with your institution |
| 18a, 18b | Funding, conflicts of interest | Missing | Author to supply |
| 18c, 18d | Protocol, registration | State it | Not pre-registered |
| 18e | Data availability | Covered | Public CDC files + download script |
| 18f | Code availability | Covered | Public GitHub repository, Colab notebook |
| 19 | Patient and public involvement | State it | None so far |
| 20a | Participant flow | Partly | Add a flow figure: raw adults to 39,492 |
| 20b | Participant characteristics | Partly | Check the paper has a characteristics table by cycle |
| 20c | Distributions versus development data | Covered | Covariate-shift analysis |
| 21 | Participants and events per analysis | Partly | Counts are in the reports; put them in the paper |
| 22 | Full model details for third-party use | Partly | Bundles, parameters, model cards committed; document how to run them |
| 23a | Performance with CIs, including subgroups | Covered | Subgroup tables exist |
| 23b | Heterogeneity in performance across clusters | Partly | Per-cycle AUROCs in `reports/input_selection_cv.json` |
| 24 | Model updating results | State it | None |
| 25 | Interpretation, including fairness | Partly | Use the claims ledger |
| 26 | Limitations | Partly | Use the paragraph in section 2 |
| 27a | Poor-quality or unavailable inputs | Covered | Optional inputs, input ablation |
| 27b | User interaction, expertise | Partly | Clinician rating (below) |
| 27c | Next steps | Missing | External validation, longitudinal outcome, lung extension |

## 5. What the new scripts add

| Script | Run where | Addresses |
|---|---|---|
| `scripts/colab_publication_checks.py` (check A, survey weights) | Colab | Items 5a, 12d, 23a: are the numbers representative of US adults? |
| same, check B (`--brfss`) | Colab, needs the Kaggle CSV | Items 4, 16, 23a, 27c: does a reduced model transport to another survey? |
| `scripts/make_rating_sheet.py` then `scripts/analyze_ratings.py` | Your PC (needs the model bundles, and your API key for an LLM writer); raters use a browser | Items 19, 27b and the "verified notes" claim |
| `scripts/evaluate_lung_feasibility.py` | Done locally | Item 27c (future work) |

Checks A and B and the rating study are only evidence once their output exists; until then the placeholders in section 2 stay open.
