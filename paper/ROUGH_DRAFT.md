# ROUGH DRAFT: running notes for the paper (updated as we go)

Status: working draft, not the paper. Plain wording on purpose. Numbers come from `reports/*.json`; check them again before final writing.
Kept local, not pushed, so the paper's own text is not public before submission (a public copy would show up as a "match" in plagiarism checkers).
Last updated: 2026-12-23.

---

## 1. Idea and aim

- Diabetes, high blood pressure and heart disease often occur together; diabetes and high blood pressure raise heart risk. Most tools check one disease at a time.
- Aim: one tool that uses routine check-up numbers to give a risk for all three, explains why, says "uncertain" instead of guessing, and drafts a note that is checked before a doctor signs it.
- Use: screening at clinics, primary care and health camps, to decide who needs a proper test first. It does not diagnose or prescribe.

## 2. Data and model

- US national health survey (NHANES).
  - Training: 2005-2016, 33,967 adults.
  - Main test: 2017-18, 5,525 adults.
- Inputs: age, sex and BMI required; 24 optional inputs (blood pressure, blood sugar tests, cholesterol, smoking, family history, routine blood and urine tests, lifestyle).
- **Strict mode (honest):** the model never uses blood sugar to predict diabetes, nor blood pressure to predict high blood pressure.
- Model: a chain of three XGBoost models. Diabetes and blood pressure feed into heart disease.
- Extras:
  - an "uncertain" flag (conformal sets, about 90% reliable on complete records);
  - explanations, with heart risk split into direct vs through diabetes or blood pressure;
  - a doctor note checked against the model;
  - a screening model for adults who do not know they are ill.

## 3. Main results (honest)

| Test | Diabetes | Blood pressure | Heart | Overall |
|---|---|---|---|---|
| 2017-18 (held back) | 0.873 | 0.843 | 0.853 | 0.856 |
| 2021-23 (newer, untouched at the time) | 0.852 | 0.806 | 0.833 | 0.830 |

- Also held on 1999-2004 adults and on Korea's national survey, each with pass/fail rules written before testing.
- vs logistic regression: +0.024 (2017-18) and +0.020 (2021-23), intervals above zero. vs random forest: +0.010.
- vs heart risk scores used in clinics (ranking only): Pooled Cohort Equations 0.723 and Framingham 0.732, against ours 0.795 and 0.827 on the same adults.
- Deep learning models (MLP, RealMLP, TabNet, TabTransformer): none better.
- **Not achieved:** the chain is not more accurate than three separate XGBoost models (0.000 on 2017-18, -0.001 on 2021-23).

## 4. Limits we found and what we did

| Limit | What we did | Result |
|---|---|---|
| Lower on newer years (0.830) | Tried learning from every year, 1999-2023 (see 7) | +0.003 only; failed a safety rule, not adopted |
| Missing tests make the 90% promise slip | Warning in the app; blank-aware recalibration | Worst case 0.86 -> 0.91; switched on after seeing the result (disclosed) |
| Under-covers adults 60+ | Special rule for 60+ | Every group >= 0.90 on 2017-18 |
| Weaker on undiagnosed people | Separate screening model | +0.021 diabetes, +0.030 blood pressure, rules passed twice; in the app |
| Survey data only | Needs hospital data access | Open |

## 5. How others compare (citation study around Dinh et al. 2019)

- Checked all 342 papers citing Dinh 2019; 21 use NHANES for these diseases with a reported score.
- Headline scores climb 0.835 (Yu 2010) -> 0.862 (Dinh 2019) -> 0.875 (TriScreen 2026). Most of the climb comes from easier testing and inputs close to the label.
- Fair gains over a simple model: +0.02 to +0.05, shrinking with stricter tests.
- TriScreen-MTL 2026 (closest rival, diabetes/kidney/heart):
  - Same 2021-23 adults: heart 0.836 vs ours 0.833, with the same disease definition.
  - Diabetes: equal (0.875) when we compare like with like.
  - Their multitask design also did not beat single models.
- What only we have: hypertension in the same tool, the "uncertain" flag with a checked promise, direct vs indirect explanations, checked notes, the screening model, three outside tests, and rules written before every test.

## 6. Data ceiling

- Half of the training data: 0.8536; three quarters: 0.8551; all: 0.8560. The curve is flat.
- Adding 1999-2004 (+15,000 adults): +0.0011.
- Eight extra groups of survey questions: about 0.

## 7. Learning from every year (pre-set test)

- Model trained on 1999-2018 plus half of 2021-23, scored on the other half: +0.0027 overall (real), and heart-risk calibration much better.
- Failed rule 4: diabetes "uncertain" flag reliability fell from 92.7% to 90.4%, a drop of 2.3 points against a 2-point limit.
- Not adopted. The current model stays.

## 8. Inflation audit: how shortcuts fake high scores (same data)

| What was done | Score |
|---|---|
| Honest (ours) | 0.856 |
| Disease's own blood tests as inputs | 0.911 (+0.055) |
| "Signs of care" questions (chest pain, cholesterol medicine) | 0.873 (+0.017; heart +0.035) |
| Random split instead of later years | 0.866 (+0.010) |
| Fake patients (SMOTE) before splitting | 0.947 (+0.091) |
| Best of 8 models chosen on the test | 0.857 (+0.001) |
| All together | **0.973**, "accuracy" 92% |

Saying "healthy" to everyone already scores 73% accuracy. Honest accuracy is 83%.

**Line for the paper:** "With the shortcuts common in this field, the same data would report 0.97; we report 0.86, and we measure the difference."

## 9. Still open

- Hospital or clinic data, with ethics approval (MIMIC-IV needs the CITI course and PhysioNet approval).
- Putting the website online.
- Doctor review of the notes and the knowledge files.
- Decide what goes into the Word paper.
- Ask the guide about the AI-use disclosure rule.

## 10. Disclosures the paper must carry

- The blank-aware "uncertain" sets were switched on after seeing the 2017-18 result, with one pre-set rule missed by 0.003.
- Covariate re-weighting of the "uncertain" flag was adopted after plain calibration under-covered on 2017-18.
- 2017-18 is no longer an untouched test for those choices. 2021-23, 1999-2004 and Korea have been used once each.
- Kidney and liver tests partly reflect disease already present, so the tool detects current status.
- Survey data only. Heart disease is self-reported.

## 11. The shortcuts, why they are wrong, and which checklist catches them

Two official checklists, both published in the BMJ, are what reviewers of medical AI papers use now:

- **TRIPOD+AI** (Collins et al., BMJ 2024, doi 10.1136/bmj-2023-078378). A reporting checklist, the list of what a paper must say:
  - data source and who was included;
  - how the disease (outcome) was defined;
  - which inputs were used and when they are available;
  - how data were split and tested;
  - how missing data and class imbalance were handled;
  - both discrimination (AUROC) and calibration;
  - fairness across groups;
  - code and data availability.
- **PROBAST+AI** (Moons et al., BMJ 2025, doi 10.1136/bmj-2024-082505). A risk-of-bias tool, used to judge whether a model's numbers can be trusted. It looks at participants and data, inputs, outcome, and analysis.
- Our earlier item-by-item mapping to TRIPOD+AI is in `paper/FRAMING_AND_TRIPOD_AI.md`.

| Shortcut | How it is done | Why it is wrong | Checklist concern | Size on our data |
|---|---|---|---|---|
| SMOTE before splitting | Fake patients made from real ones, then split | Near-copies of training patients sit in the test | PROBAST+AI analysis; TRIPOD+AI "how imbalance was handled" | +0.091 (heart 0.982) |
| Label-defining inputs | Glucose/HbA1c to predict diabetes, blood pressure to predict hypertension | The model reads the diagnosis | PROBAST+AI inputs and outcome: inputs must not be part of the outcome definition | +0.055 |
| Consequence-of-care inputs | "Told to take cholesterol medicine", chest pain, aspirin | Learns "already a patient" | Inputs must be available, and meaningful, when the tool is used | +0.017 (heart +0.035) |
| Random split | Test on random people from the same years | Not how the tool meets new patients | TRIPOD+AI split and validation reporting; PROBAST+AI optimism | +0.010 |
| Best model chosen on the test | Many models, report the best on the test | The test becomes part of training | PROBAST+AI analysis (overfitting, optimism) | +0.001 here |
| "Accuracy" only | Report % correct | Saying "healthy" to all already scores 73% | TRIPOD+AI asks for discrimination and calibration | 92% vs honest 83% |

**Why such papers still get published:**
- Reviewers rarely re-run code.
- The tricks sound like good practice.
- Many authors don't realise they did it.
- Some journals review quickly and lightly.
- Code is often not shared.
- High numbers attract attention.

**Our position:** we avoid every row above and measure each one's size on our own data (section 8).

## 12. SMOTE + Boruta done properly (the popular recipe, tested honestly)

Already in our model comparison (`reports/metrics.json`, strict mode, trained 2005-2016, tested 2017-18). SMOTE and Boruta were applied only inside the training data.

| Model | Diabetes | Blood pressure | Heart | Macro | Calibration error (heart) |
|---|---|---|---|---|---|
| XGBoost (ours, no SMOTE) | 0.873 | 0.843 | 0.851 | 0.856 | 0.006 to 0.011 |
| XGBoost + Boruta + SMOTE (done properly) | 0.859 | 0.842 | 0.831 | 0.844 | **0.052** |
| Same data, SMOTE before the split (the shortcut) | 0.973 | 0.886 | 0.982 | 0.947 | (not meaningful) |

- Done properly, SMOTE + Boruta is a little **worse** (-0.012), and its risk percentages are badly off. Heart risk is over-predicted, because SMOTE teaches the model that sick people are as common as healthy ones.
- This matches van den Goorbergh et al., JAMIA 2022 (doi 10.1093/jamia/ocac093): imbalance corrections such as SMOTE distort risk estimates and give no real gain in AUROC.
- **The high SMOTE numbers in other papers come from doing it before the split, not from SMOTE itself.**

## 13. Do others follow TRIPOD and PROBAST? (mostly no)

- **Our screen:** 0 of the 301 abstracts citing Dinh 2019 mention TRIPOD or PROBAST (abstracts only, full texts not checked).
- **Dinh 2019 full text:** no TRIPOD mention, though TRIPOD existed since 2015. Random splits, no confidence intervals, no calibration.
- **TriScreen-MTL 2026:** whether it names TRIPOD was not in what we read, but it follows much of it in practice (temporal test, CIs, calibration, subgroups).
- **Across medicine** (152 ML prediction studies, 2018-2019, Andaur Navarro et al.):
  - PROBAST: **87% at high risk of bias**, mostly in the analysis (BMJ 2021, doi 10.1136/bmj.n2281).
  - TRIPOD: a median of **38.7% of items reported**. Full performance reported in about 6%, model specification in about 5%, flow of participants in about 4% (BMC Med Res Methodol 2022, doi 10.1186/s12874-021-01469-6).

**For our paper:**
- Include a TRIPOD+AI checklist table in the supplement (start from `paper/FRAMING_AND_TRIPOD_AI.md`).
- Do a PROBAST+AI self-assessment.
- Add a participant flow diagram (adults surveyed -> examined -> with labels -> used).

These turn "we followed good practice" into checkable proof.

## 14. Participant flow (TRIPOD+AI item 20a), counted from our data

```
NHANES 2005-2018, all participants in the demographics files ............ 70,190
  (2005-06 10,348 | 2007-08 10,149 | 2009-10 10,537 | 2011-12 9,756 | 2013-14 10,175 | 2015-16 9,971 | 2017-18 9,254)
        |
        |  excluded: younger than 20 (heart-disease questions are asked of adults 20+) ... 30,441
        v
Adults aged 20+ .......................................................... 39,749
        |
        |  excluded: at least one disease could not be determined ................. 257
        |     (diabetes 25, hypertension 47, heart disease 194; some overlap)
        v
Analysed ................................................................. 39,492
        |
   +----+------------------------------------------+
   v                                               v
Training: 2005-2016 ........ 33,967       Test: 2017-18 ........................ 5,525
  diabetes 5,688 (16.7%)                    diabetes 1,167 (21.1%)
  hypertension 14,078 (41.4%)               hypertension 2,544 (46.0%)
  heart disease 3,750 (11.0%)               heart disease 691 (12.5%)
  none / one / two / all three:
  17,763 / 10,149 / 4,798 / 1,257
```

Outside test sets, each with its own flow in its report: 2021-23 (7,751 adults), 1999-2004 (in `reports/earlier_cycles_ABC_*.json`), Korea (in `reports/knhanes_K_*.json`).

**To do / to state:**
- Pregnant women were NOT excluded. State it, or test the effect of excluding them (TRIPOD+AI 6b).
- Missing inputs are kept, not dropped: the model handles blanks, and section 4 shows what blanks cost.

## 15. TRIPOD+AI checklist (Collins et al., BMJ 2024; 27 items, 52 rows) with our status

Status: **Done** = evidence exists in the repo or reports. **Partly** = something is missing. **To do** = needs writing or a decision. **Author** = only the author can fill it.

| Item | What it asks (short) | Our status |
|---|---|---|
| 1 Title | Say it is a prediction-model study; name the population and outcome | **To do (author)**: the department title names only the outcomes; suggested subtitle in `FRAMING_AND_TRIPOD_AI.md` |
| 2 Abstract | Follow the TRIPOD+AI for Abstracts list | To do: check the abstract against it |
| 3a Context | Diagnostic or prognostic, rationale, existing models | Done: diagnostic (current status); existing models in sections 5 and 13 |
| 3b Purpose | Target population, place in care, users | Done: adults at check-ups, screening, doctors |
| 3c Inequalities | Known health gaps between groups | Partly: we have subgroup results; add a sentence on known gaps |
| 4 Objectives | Development, evaluation or both | Done: both |
| 5a Data sources | Sources and why; representativeness | Done: NHANES (national survey); outside sets 2021-23, 1999-2004, Korea |
| 5b Dates | When data were collected | Done: survey cycles 1999-2023 |
| 6a Setting | Centres and locations | Done: NHANES mobile examination centres across the US |
| 6b Eligibility | Who was included | Partly: adults 20+, all three labels determined; **pregnancy not excluded, state it** |
| 6c Treatments | Treatments received and handling | Partly: medicines count toward labels (insulin, pills, BP medicine); say so |
| 7 Pre-processing | Cleaning and checks, similar across groups | Done: recoding, lab-scale conversion (`COBAS_TO_EARLIER`), CDC bridging for 2021-23 |
| 8a Outcome | Definition, how and when | Done: diabetes, hypertension and CVD definitions (`labels.py`); same visit |
| 8b Subjective outcome | Assessors | Partly: CVD is self-reported, labs are objective; state it |
| 8c Blinding of outcome | Actions to blind | To do: state "labs measured by NHANES, no blinding action by us" |
| 9a Choosing inputs | How inputs were chosen | Done: leave-one-cycle-out on training cycles only (`input_selection_cv.json`) |
| 9b Inputs defined | All inputs, timing | Done: 27 inputs, same visit |
| 9c Subjective inputs | Assessors | Partly: questionnaire items are self-reported; state it |
| 10 Sample size | Why the size is enough | Partly: thousands of cases per disease; **add a formal sample-size check (Riley method)** |
| 11 Missing data | How handled | Done: blanks kept, handled by XGBoost; blank-input test (`missing_inputs_*.json`) |
| 12a Data use | How data were split | Done: by survey years (2005-2016 train, 2017-18 test) |
| 12b Input handling | Transformations | Done: trees, no scaling needed; logistic baseline standardised |
| 12c Model | Type, steps, tuning, internal validation | Done: XGBoost chain, Optuna tuning on training cross-validation |
| 12d Heterogeneity | Across clusters (cycles, countries) | Done: per-cycle results, Korea |
| 12e Measures | Performance measures and comparisons | Done: AUROC, calibration, decision curves, paired comparisons |
| 12f Updating | Recalibration after evaluation | Done, disclosed: covariate re-weighting and blank-aware sets (post hoc) |
| 12g Prediction code | How predictions were made | Done: code and model bundles public |
| 13 Class imbalance | If used, why and how | Done: not used in the final model; SMOTE comparison shown (section 12) |
| 14 Fairness | Approaches to fairness | Partly: subgroup results and the 60+ rule; write the rationale |
| 15 Output and thresholds | Output type, threshold setting | Done: probability, F1-based cut, conformal "uncertain" |
| 16 Dev vs evaluation differences | Setting, eligibility, outcome, inputs | Done: shift tables, lab-scale and BP-device changes for 2021-23 |
| 17 Ethics | Approving body, consent | **Author**: NHANES approved by the NCHS ethics board with consent; ask the department if our use of public data needs a waiver |
| 18a Funding | Source and role | **Author** |
| 18b Conflicts | Declarations | **Author** |
| 18c Protocol | Where to find it | Done: `paper/PROTOCOL_*.md`, each committed before scoring (git timestamps) |
| 18d Registration | Registry or "not registered" | To do: state "not registered in a registry; protocols time-stamped in a public repository" |
| 18e Data | Availability | Done: NHANES public. Korea data cannot be shared (KDCA pledge) |
| 18f Code | Availability | Done: public GitHub repository |
| 19 Patient and public involvement | Any, or none | To do: state "none" |
| 20a Flow | Participant flow | Done: section 14 |
| 20b Characteristics | Overall and by source, missing data | Partly: in reports; build a "Table 1" |
| 20c Dev vs eval distributions | Compare predictors and outcomes | Done: shift tables |
| 21 Numbers in analyses | Participants and events per analysis | Done: section 14 and each report |
| 22 Full model | Enough detail to use it | Done: bundles and code public |
| 23a Performance with CIs | Incl. subgroups | Done |
| 23b Heterogeneity results | Across clusters | Done: per-cycle and Korea |
| 24 Updating results | After recalibration | Done: re-weighting and blank-aware results, disclosed |
| 25 Interpretation | Incl. fairness, prior studies | Partly: write it (sections 5, 8, 13 give the material) |
| 26 Limitations | Bias, uncertainty, generalisability | Done: section 10 |
| 27a Poor input data | How users should handle it | Done: blank-input warning in the app |
| 27b User interaction | Who uses it, expertise | Done: doctor sign-off, notes |
| 27c Next steps | Applicability research | Done: hospital data, MIMIC-IV, prospective use |

**Summary (counted):** 35 of 52 rows done, 9 partly done, 5 to do (mostly one-line statements), 3 for the author (ethics, funding, conflicts). For comparison, the median ML paper reports about 39% of TRIPOD items (section 13).

## 16. PROBAST+AI self-assessment (Moons et al., BMJ 2025; 34 questions + 6 applicability items)

Answers: Y yes, PY probably yes, PN probably no, N no, NA not applicable. **This is a self-assessment and therefore not independent; a second person (guide or classmate) should rate it too.**

**Part 1, model development (quality)**

| Q | Question (short) | Answer | Why |
|---|---|---|---|
| 1.1 | Appropriate data source | Y | National survey with standard exams and labs |
| 1.2 | Appropriate design | Y | Cross-sectional design suits a current-status (diagnostic) model |
| 1.3 | Representative inclusion | PY | Only 257 adults excluded; pregnancy not excluded; survey weights not used in fitting (a weighted check is reported) |
| 2.1 | Inputs assessed alike for all | PY | Lab analyzers changed across years; converted with CDC equations |
| 2.2 | Pre-processing alike | Y | One pipeline for all |
| 2.3 | Inputs assessed blind to outcome | Y | Standard protocol, same visit |
| 2.4 | Inputs available at time of use | Y | Routine check-up values; kidney and liver tests partly reflect disease already present (current-status caveat) |
| 3.1 | Outcome appropriate | PY / PN | PY for diabetes and hypertension (measured plus self-report); PN for heart disease (self-report only) |
| 3.2 | Outcome assessed alike | PY | HbA1c instrument and BP device changed across years |
| 3.3 | Outcome assessed blind to inputs | Y (strict) / N (full) | Strict mode never uses label-defining tests; full mode does, by design, and is reported as such |
| 3.4 | Time interval appropriate | Y | Same visit, right for detection |
| 4.1 | Sample size reasonable | Y | 33,967 adults, thousands of cases each |
| 4.2 | Inputs handled well | Y | No categorising of continuous values |
| 4.3 | Missing data handled well | PY | Kept and handled natively; cost measured |
| 4.4 | Imbalance method then recalibrated | NA | No imbalance method in the final model |
| 4.5 | Overfitting addressed | Y | Tuning by cross-validation on training years only |

**Part 2, model evaluation (risk of bias)**

| Q | Question (short) | Answer | Why |
|---|---|---|---|
| 1.1-3.4 | As above | As above | Same data and definitions |
| 4.1 | Not apparent performance only | Y | Later years, earlier years, Korea |
| 4.2 | Sample size reasonable | Y | 5,525 (691 heart cases); 7,751 in 2021-23 |
| 4.3 | Missing data handled | PY | Blanks kept; complete-exam subset reported |
| 4.4 | Evaluated without imbalance correction | NA / Y | No correction; the SMOTE comparison was evaluated on untouched data |
| 4.5 | No leakage with splitting | Y for accuracy; **PN for the "uncertain" flag on 2017-18** | Two calibration choices were made after seeing 2017-18; earlier cycles are the independent check |
| 4.6 | Resampling replicated all steps | Y | Boruta, SMOTE and tuning ran inside training folds |
| 4.7 | Performance evaluated well | Y | Discrimination, calibration, net benefit, CIs |

**Applicability (both parts)**
- Participants: **concern for clinic use** (general-population survey, not clinic patients).
- Inputs: low concern.
- Outcome: low concern for current-status screening; some concern for heart disease (self-report).

**Overall (self-rated)**
- Development quality: low concern.
- Risk of bias: low for accuracy claims; some concern for the "uncertain"-flag claims on 2017-18 (post-hoc choices).
- Applicability: high or unclear concern for clinical use until a hospital or clinic test is done.
