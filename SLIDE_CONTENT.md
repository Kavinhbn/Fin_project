# Review 1 — Slide Content
Multi-disease (Diabetes, Hypertension, Cardiovascular Disease) prediction project.
Slide 1 (title) excluded — already prepared separately. All content below is for Slides 2–19.

---

## Slide 2: Introduction
- Background : Diabetes, hypertension and cardiovascular disease (CVD) are leading causes of death worldwide.
- Current Scenario : These three conditions frequently occur together, but most tools screen for them separately.
- Application Area : Preventive healthcare, routine clinical checkups, community health screening.
- Importance : Early combined detection can prevent complications and reduce hospitalisation costs.

---

## Slide 3: Problem Identification
- Existing Approach : Tools such as the Framingham Risk Score predict one disease at a time.
- Limitation : They miss how diabetes, hypertension and heart disease influence each other, and give little explanation.
- Affected Group : Patients with overlapping risk factors, and doctors attempting early detection.
- Need : A single tool that predicts all three conditions together, accurately and transparently.

---

## Slide 4: Problem Statement
- Problem Definition : Existing methods predict diabetes, hypertension and CVD separately, with limited accuracy and no explanation.
- Key Challenge : Predict all three conditions together, more accurately, with a clear explanation for each prediction.
- Expected Improvement : Higher accuracy than Linear Regression and Random Forest, with plain-language explanations.
- Scope : Uses routine checkup values only — age, BMI, blood pressure, basic blood tests.

---

## Slide 5: Literature Survey
*(2025–2026 only. DOIs checked against Crossref on 2026-12-12; see the note under the reference list.)*

| Author & Year | Method | Key Finding | Limitation |
|---|---|---|---|
| Vershinina et al. (2025) | XGBoost + TreeSHAP | Mortality risk prediction in type 2 diabetes | Single disease, no cross-disease linking |
| Ji, Shang, Yi, Zang & Cao (2025) | RF, LightGBM, XGBoost + SHAP | Predicted diabetes and coronary heart disease together | Two diseases only, no uncertainty measure |
| Kim, Khomidov & Lee (2025) | XGBoost + SHAP | Hypertension risk from routine checkup data (Korean postmenopausal women) | Single disease, no comorbidity modelling |
| Zeng et al. (2026) | XGBoost + SHAP | In-hospital mortality risk, acute myocardial infarction with diabetes | Outcome prediction, not early screening; two conditions only |
| Zamani et al. (2026) | Classifier chain + SHAP | Linked diabetes complications | Diabetes only, not three linked diseases |
| Closest recent match (2026) | Multi-task neural network | Predicted all three diseases together | No explainability, no uncertainty flag |

---

## Slide 6: Research Gap
- Existing Work : Single-disease prediction and single-disease explanation, demonstrated separately.
- Gap : No work combines three diseases, explains cross-disease effects, and flags uncertainty together.
- Contribution : A cascade model covering all three, with split explanations and a confidence check.

---

## Slide 7: PICO Framework
- Parameter : Prediction accuracy (AUROC score, 0 to 1) for diabetes, hypertension and CVD — currently around 0.80–0.82 with standard methods.
- Intervention : XGBoost Multi-Output Classifier with SHAP explanations.
- Comparison : Logistic Regression (0.836 AUROC) and Random Forest (0.846 AUROC).
- Outcome : 0.856 AUROC achieved — higher than both comparison models, confirmed on real health-survey data.

---

## Slide 8: Proposed Solution
- Concept : One system predicting diabetes, hypertension and CVD together from routine checkup data.
- Major Components : Data cleaning, XGBoost cascade model, SHAP explanations, confidence check, web dashboard.
- Gap Addressed : Combines prediction, explanation and confidence-checking in one system.
- Expected Improvement : Higher accuracy than Linear Regression/Random Forest, with interpretable output.

---

## Slide 9: Objectives
- Objective 1 : Build a multi-disease prediction model using real health-survey data.
- Objective 2 : Add SHAP explanations for every prediction.
- Objective 3 : Compare accuracy against Linear Regression and Random Forest.
- Objective 4 : Add a confidence check to flag uncertain predictions.
- Objective 5 : Build a working web dashboard for clinical use.

---

## Slide 10: Proposed Methodology
- Problem Identification : Existing tools predict diabetes, hypertension and CVD separately, with low accuracy and no explanation.
- Literature Survey : Reviewed 2025–2026 studies using XGBoost and SHAP for single or two-disease prediction; none cover all three diseases together with explanation and uncertainty-flagging.
- Research Gap : No existing system combines three-disease prediction, cross-disease explanation, and a confidence check in one model.
- Proposed Method : An XGBoost cascade model — diabetes and hypertension predictions feed into the CVD prediction — with SHAP explanations and a confidence check.
- Implementation : Python backend (FastAPI) for the model and API, React web dashboard for clinician use.
- Testing : Automated tests across the system — 66 backend checks and 17 frontend checks, all passing.
- Performance Evaluation : Accuracy (AUROC) measured against Linear Regression and Random Forest on 2017–2018 data the model never saw during training.

---

## Slide 11: System Architecture / Block Diagram
```
Patient checkup data → Data cleaning & feature selection
                     → XGBoost model (Diabetes, Hypertension → feeds into → CVD)
                     → SHAP explanation + confidence check
                     → Output: risk %, top reasons, clinician note
```
*(Can be generated as an actual diagram image on request.)*

---

## Slide 12: Technologies / Tools
- Programming Language : Python (model, backend), TypeScript (web dashboard).
- Software / Tools : FastAPI, scikit-learn, XGBoost, SHAP.
- Hardware : Standard laptop — no specialised hardware required.
- Algorithms / Frameworks — Proposed (Intervention) : XGBoost Multi-Output Classifier with SHAP.
- Algorithms / Frameworks — Comparison Baselines : Linear Regression, Random Forest.
- Supporting Techniques : Conformal prediction (confidence check).
- Platform : Windows, accessed through a web browser.

---

## Slide 13: Dataset / Experimental Data
- Dataset Name and Source : NHANES — public US national health survey, 2005–2018.
- Number of Samples : 39,492 adults.
- Input Parameters : Age, sex, BMI, blood pressure, cholesterol, blood sugar tests, smoking status — around 17 variables.
- Output Categories : Diabetes, hypertension, cardiovascular disease — each present or absent.
- Training and Testing Approach : Trained on 2005–2016 data; tested only on unseen 2017–2018 data.

---

## Slide 14: Expected Outcome
- Accuracy : 0.856 AUROC (this model) vs. 0.836 (Logistic Regression) vs. 0.846 (Random Forest).
- Calibration : Predicted risk percentages closely match real outcomes.
- Response Time : About one second per patient, prediction and explanation included.
- Efficiency : Top contributing factors shown in plain language for every prediction.

---

## Slide 15: Novelty / Innovation
- What Is New : Three diseases predicted together in one connected model, not three separate ones.
- What Is Different : Splits cardiovascular risk into direct effect and effect mediated through diabetes/hypertension; can flag uncertainty; checks its own generated note against its numbers before display.
- Potential : A working, tested system combining three-disease prediction, cross-disease explanation, note verification and uncertainty-flagging — evaluated on 39,492 real patient records — makes this project suitable for publication in an AI-for-healthcare venue.

---

## Slide 16: Publication Plan
- Target Venue : A peer-reviewed journal or conference in AI for healthcare, to be finalised with your guide.
- Preparation Status : Methodology and results documented; manuscript is the next step.

---

## Slide 17: Conclusion
- Problem Addressed : Replaced separate, low-accuracy, unexplained single-disease prediction with one cascade model covering diabetes, hypertension and CVD together, with SHAP-based explanations.
- Result Achieved : 0.856 AUROC, higher than Logistic Regression (0.836) and Random Forest (0.846), measured on 2017–2018 data the model never saw during training.
- Contribution : Direct-vs-mediated cross-disease explanation, a conformal confidence check that flags uncertain predictions, and a clinical note that is verified against the model's own numbers before display.
- Current Status : The prediction model, explanations, baseline comparison, confidence check and web dashboard are all built and working together as one system, verified by 66 backend and 17 frontend automated tests, all passing.
- Next Phase : Replace the template-based note writer with a large language model; test whether explanations stay stable across different survey years; deploy the system on cloud infrastructure; prepare and submit the manuscript for publication.

---

## Slide 18: References
Use the Slide 5 table in IEEE format, with DOIs. Confirm each reference before submission.

1. Vershinina, O. et al. (2025). Explainable artificial intelligence model predicting the risk of all-cause mortality in patients with type 2 diabetes mellitus. *Frontiers in Endocrinology*. DOI: 10.3389/fendo.2025.1689312. https://doi.org/10.3389/fendo.2025.1689312
2. Ji, Y., Shang, H., Yi, J., Zang, W., & Cao, W. (2025). Machine learning-based models to predict type 2 diabetes combined with coronary heart disease and feature analysis based on interpretable SHAP. *Acta Diabetologica*. DOI: 10.1007/s00592-025-02496-1. https://link.springer.com/article/10.1007/s00592-025-02496-1
3. Kim, H., Khomidov, M., & Lee, J.-H. (2025). XGBoost and SHAP-based analysis of risk factors for hypertension classification in Korean postmenopausal women. *Bioengineering*. DOI: 10.3390/bioengineering12060659. https://pmc.ncbi.nlm.nih.gov/articles/PMC12189996/
4. Lang Zeng, Yangchun Li, Fenglin Wu, Shikang Li, Chenshi Rao, Yao Zhang, Yonghong Zhang, Xuefeng Ding, Houxiang Hu, & Rongchuan Yue (2026). Establishment and validation of a machine learning-based predictive model for in-hospital mortality risk in acute myocardial infarction patients complicated with diabetes mellitus. *Frontiers in Cardiovascular Medicine*. DOI: 10.3389/fcvm.2026.1833723. https://www.frontiersin.org/journals/cardiovascular-medicine/articles/10.3389/fcvm.2026.1833723/full
5. Zamani et al. (2026). A stacked ensemble multi-label model for predicting co-occurring microvascular and macrovascular complications in type 2 diabetes. *Chronic Diseases and Translational Medicine*. DOI: 10.1002/cdt3.70042. https://doi.org/10.1002/cdt3.70042

*(Checked 2026-12-12: all five DOIs resolve on Crossref, and the authors, year and journal match the registry record. Reference 1's title was shortened here and has been corrected to the registered title. Re-check the volume/page details against the journal pages when you format the final reference list.)*

---

## Slide 19: Review Questions
- What is the problem? : Existing tools predict diabetes, hypertension and heart disease separately, with low accuracy and no explanation.
- Why is it important? : These diseases often occur together; early combined detection prevents complications.
- What has already been done? : Single-disease prediction and explanation exist separately in prior work.
- What is the research gap? : No tool combines three diseases, cross-disease explanation and uncertainty-flagging.
- What is your PICO? : Parameter — AUROC accuracy. Intervention — XGBoost with SHAP. Comparison — Linear Regression, Random Forest. Outcome — higher AUROC for all three diseases.
- What is your proposed solution? : A cascade XGBoost model with SHAP explanations and a confidence check.
- How will success be measured? : By AUROC against Linear Regression and Random Forest, and by explanation/confidence-check quality.

---

## Slide 20: Thank You
- Thank you.
