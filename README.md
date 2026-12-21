# Triad — Explainable Multi-Disease Risk Platform

Predicts diabetes, hypertension and cardiovascular disease (CVD) together from routine
checkup data, explains every prediction, and generates a clinician-reviewable note whose
claims are checked against the model's own numbers before they're shown.

Trained on real NHANES 2005–2018 data (39,492 US adults). Research prototype — **not
validated for clinical use.**

## Why "together"?

Most risk tools treat each disease in isolation. Here, the diabetes and hypertension
predictions feed into the CVD model as extra inputs (a classifier chain), and each CVD
estimate is decomposed into how much comes directly from the patient's own numbers versus
how much is mediated through the other two conditions.

## What's in here

| | |
|---|---|
| **Prediction** | XGBoost classifier chain, tuned with Optuna, compared against Logistic Regression / Random Forest / LightGBM / CatBoost / a stacking ensemble, and a Boruta+SMOTE variant — all evaluated on data the model never trained on |
| **Explainability** | TreeSHAP-based per-disease drivers, split into direct vs. comorbidity-mediated effects |
| **Uncertainty** | Conformal prediction — the model can say "uncertain" instead of forcing a confident answer it can't back up |
| **Clinical notes** | Structured claims checked against the model's SHAP output and an OKF-format medical knowledge graph before rendering; unverified claims are dropped, not shown |
| **Frontend** | React clinician dashboard — assess a patient, review explanations, generate/review a note, browse the model's own evaluation results |

Full architecture, honest accuracy numbers, and the PICO framing are in
[PROJECT_PLAN.md](PROJECT_PLAN.md). Guidance for anyone (human or AI) working on this code
is in [CLAUDE.md](CLAUDE.md).

## Results at a glance

Numbers come from `reports/` (re-check `reports/metrics.json` after any retrain). Trained on NHANES 2005-2016 (33,967 adults),
tested on the untouched 2017-2018 cycle (5,525 adults), bootstrap 95% intervals in the reports. "Strict" means the measurement
that defines a disease (glucose/HbA1c for diabetes, blood pressure for hypertension) is **hidden** from that disease's model, so it
has to be found from everything else; "full" lets the model see it.

| Macro AUROC, 2017-18 test cycle | Strict (honest screening) | Full |
|---|---|---|
| Logistic regression | 0.836 | 0.895 |
| Random forest | 0.846 | 0.907 |
| LightGBM / CatBoost | 0.854 / 0.854 | 0.909 / 0.911 |
| Independent XGBoost, one per disease | 0.856 | 0.911 |
| **Classifier-chain cascade (this project)** | **0.856** (diabetes 0.873, hypertension 0.843, CVD 0.853) | **0.911** (diabetes 0.968) |

What holds up, and what does not:

- The cascade beats logistic regression (+0.020, 95% CI +0.017 to +0.024) and random forest (+0.010, +0.008 to +0.013) in a paired
  bootstrap. It does **not** beat independent XGBoost; the contribution is the direct-vs-mediated explanation, notes whose claims are
  verified before they are shown, and abstention, not a higher AUROC.
- Accuracy rose from 0.824 to 0.856 between the first version and this one because 15 optional routine inputs were added (family
  history, pulse, blood chemistry, blood count, urine albumin), chosen by leave-one-cycle-out validation on the training cycles only.
  Seed averaging, tuned depth, stacking, Boruta+SMOTE and eight further input groups added nothing worth shipping.
- Conformal sets reach 0.908 / 0.917 / 0.940 coverage (target 0.90) on the test cycle, at the cost of leaving 30% / 40% / 35% of
  patients "uncertain". Measured on the 2005-2016 cycles, coverage falls short for adults 60 and over (0.83 / 0.88 / 0.80), which the paper reports as a limit.
- A later cycle (2021-23) was scored once under a protocol written first: the cascade still beat logistic regression
  (+0.020), but absolute accuracy was lower (0.830 vs 0.847), and it finds adults who do not yet know they are ill less well
  (AUROC 0.836 diabetes, 0.807 hypertension) than already-diagnosed adults.
- An earlier era (NHANES 1999-2004, 15,077 adults) was also scored once under a protocol written first: all three accuracy
  claims repeated in each of the three cycles (cascade beats logistic regression by +0.025 and the random forest by +0.009; the added inputs
  by +0.023) and accuracy did not fall (macro 0.850). The cascade still shows no practical gain over independent XGBoost (+0.0004).
- Against a rule a clinic could compute by hand (age + sex + BMI), measured on the 2005-2016 training cycles only, the model is clearly more
  useful for finding undiagnosed diabetes (65.4% of cases found when the top 20% of adults are flagged, against 49.0%) and only modestly
  for hypertension (56.5% against 50.7%; a logistic regression on all inputs finds 51.1%, hardly more than the simple rule).
- A second country (Korea, KNHANES 2019-2021 and 2024, 22,005 adults) was scored once under a protocol written first, with a
  reduced 17-input model (only the inputs both surveys measure the same way; labels rebuilt from Korean questions, no heart-failure
  question). Both pre-set rules passed: the cascade beat logistic regression (+0.014) and the random forest (+0.003, small) in every
  year, and re-weighted conformal coverage was 0.906 / 0.924 / 0.890. Two honest limits: probabilities were not calibrated without
  refitting (CVD risk predicted 0.101, observed 0.054), and re-weighting lowered CVD coverage rather than helping. The raw KNHANES
  files are not in this repository (KDCA terms).
- Mostly one US survey, cross-sectional labels, no hospital data: a research prototype, not a clinical tool.

## Running it

**Backend**
```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements-dev.txt
copy .env.example .env   # fill in anything you need - all settings default to local/dev-safe
.venv\Scripts\python -m uvicorn api.main:app --reload --port 8000
```
Runs against a placeholder heuristic model until you've trained one (see below); API docs at
`/docs`. By default (`AUTH_MODE=dev`, no `DATABASE_URL`) there's no password and data is
in-memory - nothing above is required to just run it locally. See **Optional: real login,
Postgres, Groq** below to turn on the production-shaped pieces.

**Frontend**
```powershell
cd frontend
npm install
npm run dev
```
Defaults to in-memory demo data (`VITE_API_MODE=mock`). Set `VITE_API_MODE=live` and
`VITE_API_URL=http://localhost:8000` in a `.env.local` to talk to the real backend.

**Optional: real login, Postgres, Groq** (all three are independent; turn on what you need)
```powershell
# In .env: set DATABASE_URL to a Postgres connection string (e.g. a free Neon project),
# AUTH_MODE=password, and a JWT_SECRET (any long random string).
.venv\Scripts\python scripts\init_db.py      # creates tables, safe to re-run
# Set SEED_<ROLE>_EMAIL/NAME/PASSWORD in .env for whichever roles you want an account for:
.venv\Scripts\python scripts\seed_users.py

# In .env: set GROQ_API_KEY (free at console.groq.com) to replace the deterministic
# TemplateWriter with a real LLM note-writer - every claim it produces still goes through
# the same model-output/knowledge-graph verifier, so a bad response is dropped, not shown.
```

**Training the real model** (needs NHANES data — see `scripts/download_nhanes.py`)
```powershell
.venv\Scripts\python scripts\download_nhanes.py
.venv\Scripts\python -m models.train --trials 20 --boot 500
.venv\Scripts\python -m models.package
```
The API automatically picks up `models/artifacts/` once it exists.

**Tests**
```powershell
.venv\Scripts\python -m pytest              # backend
cd frontend && npx playwright test          # frontend (mock)
```

## Status

Working end-to-end: data pipeline, trained model, SHAP explanations, conformal sets, note
verifier + knowledge graph, API, UI, real login (bcrypt + JWT), Postgres persistence, and a
real LLM note-writer (Groq, with an automatic fallback to the deterministic writer on any
failure), the paper (Word build in `scripts/build_paper_docx.py`) and its pre-registered validation protocols in `paper/`. Not yet done: an
actual public deployment (code is ready for Render/Vercel/Neon; needs accounts created), an external-population test (another country's survey). See PROJECT_PLAN.md for the full
status table.
