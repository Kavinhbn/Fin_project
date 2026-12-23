# How far did this field actually improve? A citation-lineage study around Dinh et al. 2019

Date of search: 2026-12-23. Sources: the OpenAlex citation graph (citing and cited works, abstracts), full texts read for the three key papers. All of our own numbers come from `reports/*.json`.

## The short answer (plain English)

- The **headline** accuracy in this field climbs from paper to paper: 0.835 (Yu 2010), then 0.862 (Dinh 2019), then 0.875 (TriScreen-MTL 2026) for diabetes. **Most of that climb is not better methods.** It comes from easier test designs (random splits instead of later years), different disease definitions, and lab inputs that are close to the label.
- When a paper compares its fancy model with a **simple logistic regression on the same data**, the real gain is about **+0.02 to +0.05**. When the test is on later years with a proper paired comparison, it is about **+0.02** (our result, repeated on 2021-23).
- **Extra architecture on top of a good boosted-tree model adds about nothing.** Three independent results agree:
  - TriScreen-MTL: multitask vs single-task is +0.006 / +0.001 / +0.004.
  - Our cascade vs independent XGBoost: 0.000 on 2017-18 and -0.001 on 2021-23.
  - Our neural baselines: RealMLP is equal to XGBoost, and the other neural models are lower.
- So the honest place for our paper is not "higher AUROC". It is the **strictest test design in this lineage** (no label leakage, held-out years, three outside tests), **plus things nobody else in the lineage has**: hypertension in the same system, an "uncertain" flag with a checked 90% promise, verified notes, and the screening model for undiagnosed adults (+0.021 / +0.030).

## 1. Method

1. **Anchor paper**: Dinh A, Miertschin S, Young A, Mohanty SD. *A data-driven approach to predicting diabetes and cardiovascular disease with machine learning.* BMC Med Inform Decis Mak 2019;19:211, doi 10.1186/s12911-019-0918-5. It has 570 citations in OpenAlex, and it is the paper closest to ours (NHANES, diabetes + CVD, XGBoost, AUROC).
2. **Backward**: its 35 references. The only earlier NHANES machine-learning model for these diseases with an AUC is Yu et al. 2010 (doi 10.1186/1472-6947-10-16).
3. **Forward, screened by script rather than picked by hand**:
   - All 342 journal articles citing Dinh 2019 (301 with an abstract).
   - 39 of them mention NHANES; 27 of those report an AUC/ROC; 21 of those are about diabetes, hypertension or heart disease (list in Appendix A).
4. **Full texts read**:
   - Dinh 2019, from PMC6836338.
   - TriScreen-MTL 2026, from MDPI open access.
   - The Yu 2010 and MEDWACS 2026 full texts could not be fetched (login wall or redirect stub), so for those two **only abstract numbers are used** and are marked as such.

## 2. The lineage, side by side

| Paper | Data | Disease definition | Glucose / HbA1c or BP as inputs? | Test design | Headline AUROC | Gain it claims | Gain over its own simple baseline |
|---|---|---|---|---|---|---|---|
| **Yu 2010** (abstract only) | NHANES 1999-2004 | Diabetes (diagnosed or undiagnosed) vs not | No labs (family history, age, race, weight, height, waist, BMI, hypertension) | Not stated in abstract | 0.835 (scheme I), 0.732 (scheme II) | First SVM tool | Not reported |
| **Dinh 2019** | NHANES 1999-2014 (diabetes), 2007-2014 (CVD), pooled | Diabetes = told by doctor OR glucose >= 126; CVD = 4 self-report questions | Lab models do NOT use plasma glucose; HbA1c not stated; BP is an input for CVD | Random 10-fold CV after down-sampling; feature selection maybe outside the folds; no held-out years; no CIs; no survey weights | Diabetes 0.862 (no lab), 0.957 (lab); CVD 0.831 / 0.839 | "+3% over Yu (case I), +0.4% (case II)" | XGBoost vs logistic: +0.035 (no lab), +0.091 (lab); CVD +0.008 |
| **KNHANES undiagnosed** (Sci Rep 2023, doi 10.1038/s41598-023-40170-0) | Korea 2014-2020 | Undiagnosed diabetes | Anthropometric / lifestyle only | Train 2014-18, external 2019-20 | 0.819 | ML beats statistics | +0.048 / +0.043 / +0.054 (three input sets) |
| **MEDWACS** (J Clin Epidemiol 2026, abstract only) | NHANES 1988-2018; external 2021-23 and Korea 2023 | Prediabetes OR diabetes (glucose >= 100 or HbA1c >= 5.7) | 7 self-assessment inputs incl. systolic BP | Internal + two external sets | 0.804 internal; 0.773 US, 0.780 Korea | Better decision curves | Not in abstract |
| **TriScreen-MTL** (Diseases 2026, doi 10.3390/diseases14120481) | Develop 2017-Mar 2020, test 2021-23 | Diabetes = told OR HbA1c >= 6.5 (indeterminate rows dropped, 13.5%); CKD; CVD = same 5 questions as ours | HbA1c not an input; BP, liver and kidney labs, blood count ARE inputs | Temporal test, bootstrap CIs, DeLong + Holm | 0.875 / 0.842 / 0.836 | Multitask vs single-task: not superior | MTL vs single-task net +0.006 (diabetes, significant), +0.001, +0.004 (not) |
| **Ours (Triad)** | Train 2005-2016; test 2017-18; outside tests 2021-23, 1999-2004, Korea | Diabetes = told OR HbA1c >= 6.5 OR glucose >= 126 OR medicine; hypertension; CVD = same 5 questions | Strict: no glucose/HbA1c for diabetes, no BP for hypertension | Held-out years, paired bootstrap CIs, protocols written before scoring | 2017-18: 0.873 / 0.843 / 0.853 (macro 0.856); 2021-23: 0.852 / 0.806 / 0.833 | Cascade vs independent XGBoost: none (we say so) | vs logistic: +0.024 [0.020, 0.029] (2017-18), +0.020 [0.017, 0.024] (2021-23) |

The two 2026 papers (MEDWACS, TriScreen-MTL) and Dinh 2019 are already in our related work; the KNHANES 2023 paper is new to us.

## 3. How far did they actually improve?

### 3.1 The headline numbers cannot be lined up

- **Dinh's "+3% over Yu"**: 0.862 against 0.835. But Dinh pooled 16 years and used random 10-fold cross-validation on down-sampled data, possibly selecting features before the folds. Yu used 6 years with a design we could not check. These are different tests of different populations, so the 3 points are not a measured improvement.
- **Dinh's "lab" jump** (0.862 to 0.957 for diabetes) is large even though plasma glucose was not an input. The label itself uses glucose >= 126, and the lab panel carries close correlates. Our own leakage check shows the size of this effect: full mode 0.968 against strict 0.873 on the same held-out cycle. In both papers, a number like 0.96 mostly measures how close the inputs are to the label, not the model.
- Dinh's paper also has internal inconsistencies:
  - Sample sizes: 21,131 vs 21,091; 16,426 vs 16,446.
  - "Lab inputs raise accuracy by 13-14%" vs about 9.5 and 6.5 points in its own Table 5.
  - The abstract calls an AUC "accuracy".
- **TriScreen-MTL vs us on the same years (2021-23)**. This is the closest like-for-like pair in the lineage:

  | 2021-23 adults | Diabetes | CVD |
  |---|---|---|
  | TriScreen-MTL (developed on 2017-20, rows with unclear labels dropped) | 0.875 | 0.836 |
  | Ours, all adults (trained only on 2005-2016) | 0.852 | 0.833 |
  | Ours, adults with a complete exam | 0.875 | 0.849 |

  - CVD uses the identical label, and the numbers are essentially equal.
  - For diabetes, the gap disappears once rows with missing exams are excluded, which is close to what TriScreen did by dropping unclear labels.
  - Our training data are 5 to 15 years older than theirs.
  - Diabetes definitions differ: ours also counts fasting glucose and medicines.

### 3.2 What survives a fair comparison: the gain over a simple model on the same data

| Study | Test | Fancy model minus logistic/statistical model |
|---|---|---|
| Dinh 2019 | Random CV, no CI | +0.035 (diabetes, no lab), +0.008 (CVD) |
| KNHANES 2023 | Later years (2019-20) | +0.043 to +0.054 |
| Ours | Later years, paired bootstrap | +0.024 (2017-18), +0.020 (2021-23), same in survey-weighted analysis |

The gain is real but modest, and it shrinks as the test gets stricter.

### 3.3 What does not survive: architecture on top of boosted trees

| Study | Comparison | Difference |
|---|---|---|
| TriScreen-MTL 2026 | Multitask net vs matched single-task nets (2021-23) | +0.006, +0.001, +0.004 (only diabetes significant) |
| Ours | Cascade (classifier chain) vs independent XGBoost | 0.000 (2017-18), -0.001 (2021-23) |
| Ours | RealMLP / MLP / TabNet / TabTransformer vs cascade | 0.000 / -0.011 / -0.015 / -0.010 |

Two independent groups, using different joint designs (a shared neural network vs a clinical chain), find the same thing. **That makes our negative result stronger, not weaker.** It is a replicated finding, and the joint structure should be justified by explanation and consistency, not by accuracy.

## 4. What our paper can honestly claim as new, against this lineage

| Feature | Yu 2010 | Dinh 2019 | KNHANES 2023 | MEDWACS 2026 | TriScreen 2026 | Ours |
|---|---|---|---|---|---|---|
| Diabetes + hypertension + CVD in one system | no | no (no HTN) | no | no | no (CKD instead of HTN) | **yes** |
| Label leakage removed and measured (strict vs full) | n/a | no | n/a | n/a | yes (HbA1c out) | **yes, both modes reported** |
| Held-out later years | ? | no | yes | yes | yes | **yes (2017-18 and 2021-23)** |
| Earlier years / other country tested | no | no | no | Korea | no | **1999-2004 and Korea** |
| Paired CI against baselines | no | no | ? | ? | yes | **yes** |
| Protocol written before scoring | no | no | no | ? | ? | **yes, every test** |
| Uncertainty flag with a checked 90% promise | no | no | no | no | no | **yes (conformal, re-weighted, blank-aware)** |
| Explanation split direct vs via diabetes/HTN | no | no | no | no | no | **yes** |
| Generated note checked against the model | no | no | no | no | no | **yes** |
| Model for adults who do not know they are ill | scheme II | case II | yes (0.819) | no | no | **yes, +0.021 / +0.030 over the main design** |
| Reports its own failures | no | no | no | ? | partly | **yes (blank inputs, 2021-23 drop, post-hoc choice)** |

Our weaknesses against the lineage, which a reviewer will see:
- Absolute AUROC is not higher than TriScreen-MTL's.
- TriScreen uses newer training data.
- MEDWACS validated externally in Korea with a self-assessment tool.
- None of these papers, ours included, has hospital or EHR data.

## 5. Limits of this study

- One anchor paper and one citation database (OpenAlex). Papers that do not cite Dinh 2019 are missed. This is a lineage study, not a PRISMA systematic review.
- 18 of the 21 screened studies were read as abstracts only. The Yu 2010 and MEDWACS full texts were not reachable. TriScreen's classical-model table is an image and was not read.
- AUROCs across papers use different labels, years and inclusion rules. Section 3.1 is why no row of Table 2 should be read as "better" than another.
- These numbers come from what the papers report; none were recomputed.

## 6. The one experiment that would turn this into a measured result

A **common yardstick**: re-implement the published recipes on our split (train 2005-2016, test 2017-18; then 2021-23 once) and compare them with paired bootstrap CIs:
- Yu 2010: SVM, 8 non-lab inputs.
- Dinh 2019: XGBoost no-lab and lab variants, plus their weighted ensemble.
- KNHANES 2023: 4-input and 7-input sets.
- TriScreen-MTL: shared-bottom multitask net with its 31 inputs where NHANES has them.

That would measure, on one test, how much each generation really added. It needs its own protocol written before scoring, and 2021-23 is already spent for model choices. It is allowed only as a comparison set, as in the baselines run.

## Appendix A. The 21 NHANES citing studies screened (AUC reported, target diseases)

From OpenAlex, citing W2986446268, type article, abstract mentions NHANES and an AUC.

| Year | DOI | Topic (from title) |
|---|---|---|
| 2022 | 10.1038/s41598-022-06333-1 | Cardio-cerebrovascular disease, KNHANES |
| 2022 | 10.3390/s22166155 | Adolescent diabetes screening, NHANES |
| 2022 | 10.1016/j.jns.2022.120335 | Demographics, diet, blood biomarkers (neurology) |
| 2022 | 10.32603/1993-8985-2022-25-4-116-122 | CVD in diabetic patients |
| 2023 | 10.1038/s41598-023-40170-0 | Undiagnosed diabetes, ML vs statistics, KNHANES |
| 2023 | 10.1038/s41598-023-49046-9 | Hepatitis B/C in diabetic patients |
| 2023 | 10.2459/jcm.0000000000001497 | Chronic heart disease, NHANES 2011-2018 (AUC 0.898; inputs include aspirin use and chest pain) |
| 2024 | 10.3389/fnut.2024.1397326 | Lung cancer inflammation index and mortality |
| 2025 | 10.1371/journal.pone.0335915 | CVD risk, diet, NHANES 2017-2023 (AUROC 0.814) |
| 2025 | 10.1186/s12911-025-02937-5 | ASCVD, demographics and diet, NHANES 1999-2018 (AUC 0.814) |
| 2026 | 10.3389/frai.2026.1690664 | Web-based CVD risk, NHANES 2021-23 (AUC 0.903) |
| 2026 | 10.1016/j.jclinepi.2026.112266 | MEDWACS prediabetes/diabetes self-assessment |
| 2026 | 10.3389/fdgth.2026.1834715 | Survey sample weights in ML (hypertension, diabetes) |
| 2026 | 10.5539/ijsp.v15n1p12 | Six ML models, self-reported diabetes, NHANES 2017-20 (AUC 0.756) |
| 2026 | 10.54254/2753-8818/2026.35377 | Non-laboratory diabetes screening, NHANES 2017-20 |
| 2026 | 10.3389/fendo.2026.1905144 | Liver enzymes and T2D (AUC 0.803 to 0.814) |
| 2026 | 10.63125/n2wd6t07 | Federated screening toolkit |
| 2026 | 10.36500/atenas.5.012 | Diabetes risk in young adults |
| 2026 | 10.5281/zenodo.24853287 | Diabetes and hypertension, NHANES 2017-18, leakage avoided |
| 2026 | 10.3390/diseases14120481 | TriScreen-MTL multitask diabetes/CKD/CVD |
| 2026 | 10.4238/b0msmx37 | Two-stage framework for T2D |

Two points from this list reviewers may raise:
- **Sample weights**: the 2026 Frontiers paper shows that unweighted AUCs can over- or under-state population performance. We report a survey-weighted check (2021-23 weighted macro 0.860 vs logistic 0.840).
- **Leakage in published CVD models**: the 2023 heart-disease paper reaches 0.898 with "taking low-dose aspirin" and "chest pain" as top inputs. Those are consequences of the disease, which is another reason headline numbers are not comparable.
