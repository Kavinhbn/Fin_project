# Protocol: neural tabular models and clinical risk scores as extra comparison models (cycle J)

Written 2026-12-21, **before any of these models has been scored**. Commit and push this file before running
`scripts/colab_baselines_and_positioning.py` without `--quick`, so the repository history shows the plan came first.

## Why
A reader who has seen the 2026 CardioMeta preprint (a neural multi-task model on the same three diseases) will ask two things the paper does not yet
answer: (1) is a boosted-tree cascade better than neural tabular models, and (2) is it better than the clinical risk scores doctors already use?
CardioMeta compared against TabNet, TabTransformer, RealMLP, an MLP and unnamed "Framingham-style / pooled-cohort-style" scores. This protocol fixes,
before scoring, how the same question is answered here. **It does not change the shipped model, inputs, labels, calibration or any earlier result.**

## What was looked at before this protocol was written
- The full CardioMeta PDF (arXiv 2607.15721v2, 8 pages): its baseline list, its tables, its stated settings.
- The coefficient tables and worked examples of the Pooled Cohort Equations, read from the open-source R package `bcjaeger/PooledCohort`
  (file `R/predict_risk.R` and its unit tests; part of the file reached me through a fetch tool's summary, so the unit-test values are the real check).
  The 2008 Framingham general-CVD coefficients were read from a calculator mirror (MSD Manual / EBMcalc), **not** from the paper's own table.
- Which columns the project's data frame has (`SMOKER` is "ever smoked 100 cigarettes"; the scores need current smoking, so `SMQ040` is read from
  the already downloaded CDC smoking files). **No model has been scored on any of these new models or scores.**

## Data and comparison
- NHANES 2005-2016 train, cycle J (2017-2018) test: the same split, labels, strict-mode inputs and test rows as the paper's comparison table.
- Cycle J is **not an untouched test**: the paper's comparison models were already scored on it. These models are added to that table and are not
  used to choose anything. **No setting below may be changed after seeing a result.**
- Every model (the existing ones are refitted in the same run, by the same code as `scripts/evaluate_paired_comparison.py`) is scored on identical rows.

## Models and settings (fixed now)
| Model | Library | Settings |
|---|---|---|
| Logistic, random forest, LightGBM, CatBoost, XGBoost (independent), cascade | as in the repository | unchanged; XGBoost uses `reports/best_params.json` |
| Logistic on age + sex + BMI | scikit-learn | minimal clinical-style baseline, three inputs, no calibration step |
| MLP | scikit-learn | hidden layers 128-64-32, early stopping (10% inner validation), max 200 iterations, seed 42 |
| RealMLP | `pytabkit` `RealMLP_TD_Classifier` | the authors' tuned defaults, seed 42 |
| TabNet | `pytorch-tabnet` | library defaults for the architecture; max 100 epochs, patience 10, batch 1024, virtual batch 128; 15% stratified inner validation (AUC) |
| TabTransformer | `tab-transformer-pytorch` | categorical: `RIDRETH1`, `EDUCATION`; dim 32, depth 3, heads 4, dropout 0.1, MLP multipliers (4, 2); AdamW lr 1e-3, weight decay 1e-4; batch 512; max 60 epochs, patience 8 on a 15% inner validation split (AUC) |
| TabPFN (only with `--tabpfn`) | `tabpfn` | library defaults; **training rows capped at 10,000** (stratified random subsample, seed 42), stated in the output |

All learned models: one model per disease (independent heads), the strict-mode inputs of that disease, missing values filled with the training median
plus a missing-value flag (neural models only; the boosted trees handle gaps natively), isotonic calibration on out-of-fold predictions (5 folds for the
repository models, 3 for the neural models to keep run time reasonable). No model is tuned on cycle J. The neural models are **not tuned at all**, while
XGBoost was tuned once with Optuna on the training cycles; this favours XGBoost and the paper must say so.

## Clinical risk scores (fixed now)
| Score | Used for | Rows | Inputs |
|---|---|---|---|
| Pooled Cohort Equations 2013 (10-year ASCVD) | CVD only | age 40-79, total cholesterol 130-320, systolic BP 90-200 (the ranges the reference code accepts) | age, sex, race (non-Hispanic Black = Black equation, all others = White equation, as the reference code groups them), total and HDL cholesterol, mean systolic BP, BP treatment (`BPQ040A` = 1; missing = not treated), diabetes (`DIQ010` = 1, doctor-told), current smoking (`SMQ040` 1 or 2) |
| Framingham 2008 general CVD (10-year) | CVD only | age 30-74 | the same inputs |

Rows with a missing input are excluded and the count is reported. Both scores forecast 10-year **incident** events, while the label is **current**
disease; they are used as familiar reference points for **ranking** (AUROC), not for calibration, exactly as CardioMeta used its "-style" scores, and the
paper must say that. The PCE unit tests reproduce the reference code's worked examples; the Framingham coefficients have no worked example to test
against and are flagged as read from a calculator mirror.

## Analyses (all reported, whatever they show)
1. All models, strict mode, cycle J: AUROC per disease and macro (95% interval from 1,000 resamples, the same resamples for every model), AUPRC, Brier,
   expected calibration error, fitting time, and the **paired** difference in macro AUROC, cascade minus each model.
2. CVD only, rows where a score is defined: AUROC of each score against the cascade, independent XGBoost and logistic regression on the **same rows**,
   with the paired difference (cascade minus score).
3. A "how this work differs" table against CardioMeta, MEDWACS and Dinh et al.; every cell about another paper states its source and how much of that
   paper was read (CardioMeta: full text; Dinh: first part verbatim; MEDWACS: conference abstract only). Our own cells are read from `reports/`.

## What would change the paper's text
No result changes the system. Expectations, stated now so they cannot be fitted afterwards (they are not pass/fail rules): boosted trees within about
0.01 macro AUROC of the neural models, and both clinical scores below the cascade on CVD. If a neural model beats the cascade with a paired interval
that excludes zero, the paper says so and the claim that boosted trees are as good as neural models is rewritten. If a clinical score beats the cascade
on CVD, the paper says so.

## Known limits (to be stated in the paper)
- Cycle J is not untouched; one training seed per neural model; no neural tuning (favours XGBoost); TabPFN (if run) sees only 10,000 training rows.
- PCE and Framingham are not designed for this label (current disease) or for all ages; BP treatment is missing for people who never reported being
  told they had high blood pressure, and is treated as "not treated".
- The positioning table rests on what could be read: CardioMeta in full, MEDWACS only as a conference abstract, Dinh et al. partly. Cells say "not stated"
  where the text read does not say.
- Public NHANES files only; run on Colab. The KNHANES files must never be used by this script.
