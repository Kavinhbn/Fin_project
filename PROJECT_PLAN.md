# Project Plan — ML-Based Prediction of Diabetes, Hypertension and Cardiovascular Comorbidities

## Infrastructure pivot (2026-10-24): GCP dropped, no credits available
Sections 2-7 and 10 below describe the original GCP-native plan (Cloud Run, Firestore, IAP,
Gemini). That plan was never executed — no GCP account/billing was ever set up — and is kept
only as a record of the design exploration. The actual infrastructure, decided once it was
clear no GCP credits were coming, is a free-tier equivalent with no functional loss for a
final-year project:
- **Auth**: `AUTH_MODE=password` — bcrypt-hashed accounts in Postgres, a self-issued JWT in an
  httpOnly cookie (`api/auth.py`, `api/jwt_auth.py`, `api/passwords.py`), a real `LoginScreen.tsx`.
  Replaces Google IAP (decision #4 below is superseded).
- **Database**: Postgres (Neon free tier) via `api/postgres_store.py` + `api/users_store.py`,
  same `Repository` Protocol as the in-memory store. Replaces Firestore.
- **LLM note-writer**: Groq's free API (`llm/groq_writer.py::GroqNoteWriter`, model
  `openai/gpt-oss-120b`), verified live end-to-end. Replaces the planned Gemini/MedGemma writer;
  same `NoteWriter` protocol and the same `verify()` safety gate either way, so this is a
  drop-in swap, not an architecture change.
- **Hosting**: Render (FastAPI backend) + Vercel (React frontend) free tiers, in place of
  Cloud Run. Code is deploy-ready; the actual account creation/deploy is pending (needs the
  user's accounts, not something that can be scripted ahead of time).
- Nothing in sections 1, 8 (phases 1-8, the actual ML/explainability/verifier work) changes -
  all of that was always cloud-agnostic.

## PICO check (updated 2026-12-18, after adding family history + routine lab-panel inputs, CDC lab harmonisation, alcohol input removed; retrained and re-tuned)
P: NHANES adults, routine checkup data. I: XGBoost MultiOutput/cascade + SHAP. C: Linear/Logistic Regression, Random Forest. O: higher accuracy than C.
Satisfied on real held-out data (`reports/metrics.json`, cycle 2017-18, n=5,525), strict mode (leakage-free) macro AUROC:

| Model | Strict | Full |
|---|---|---|
| Logistic Regression (C) | 0.836 | 0.895 |
| Random Forest (C) | 0.846 | 0.907 |
| LightGBM | 0.854 | 0.909 |
| CatBoost | 0.854 | 0.911 |
| XGBoost independent | 0.856 | 0.911 |
| XGBoost cascade (I) | 0.856 | 0.911 |
| XGBoost + Boruta + SMOTE | 0.844 (strict only; did not beat plain XGBoost) | — |
| Stacking ensemble (nominally highest; paired CI vs cascade includes 0) | 0.856 | 0.912 |

**2026-12-18 update.** Before this retrain the same table read: LR 0.809/0.881, RF 0.818/0.897, LightGBM 0.822/0.899, CatBoost 0.824/0.899, XGBoost 0.825/0.900, cascade 0.824/0.900, stacking 0.825/0.900. PICO's O, tested with a paired bootstrap on the untouched 2017-18 cycle (`reports/paired_comparison.json`): the cascade beats logistic regression by +0.020 macro AUROC (95% CI +0.017 to +0.024) and random forest by +0.010 (+0.008 to +0.013); it cannot be told apart from independent XGBoost (+0.001, -0.000 to +0.002) or stacking. The gain over the first version comes from 15 added optional inputs, chosen by leave-one-cycle-out CV on the training cycles only (all five groups improve 6/6 cycles): with identical independent XGBoost models, strict macro AUROC is 0.823 with the original inputs and 0.856 with all (`reports/input_ablation.json`). Conformal coverage on 2017-18 is 0.908/0.917/0.940 after covariate-shift re-weighting (plain calibration: 0.882/0.910/0.890; `reports/conformal_shift.json`).

XGBoost beats both comparison baselines by a wider, more defensible margin than the first pass (was 0.816 vs 0.805/0.810; now 0.825 vs 0.809/0.818) — the gain came from adding race/ethnicity, education, income-to-poverty ratio, physical activity and alcohol use as features (`data_preprocessing/nhanes.py`), not from a smarter algorithm. Report this honestly: the accuracy lever that worked was **more features**, not the cascade architecture or SMOTE/Boruta (both tested, neither beat plain XGBoost). The paper's real strength stays explainability + verification + abstention, not raw accuracy — 0.82-0.90 AUROC is good, not exceptional.


Living document. Update the Status table after each milestone. Facts marked (verify) come from web summaries, not official pages; confirm at cloud.google.com before relying on them.

## 1. Goal and novelty
Predict Diabetes, Hypertension and CVD together from clinical and demographic data, explain each prediction, and give the clinician a safe plain-English note.
Novelty (integrated contribution; each part alone is already published, e.g. CardioMeta arXiv 2607.15721 covers multi-task + calibration):
1. Classifier chain on a clinical disease graph (Diabetes, Hypertension -> CVD).
2. SHAP split into direct vs. through-other-disease effect.
3. Narrative verifier that checks each sentence against the model's SHAP numbers.
4. Conformal prediction sets with "not sure" abstention.
5. NHANES -> MIMIC-IV explanation-stability study (stretch).

## 2. Principle: GCP-native from day one (no migration later)
- One GCP project, region **us-central1** (Cloud Run Always Free applies only in us-central1/us-east1/us-west1 — [source](https://cloudchipr.com/blog/cloud-run-pricing), verify). Data is public NHANES, so no residency issue.
- Every real resource (data, models, DB, API, UI, secrets, logs) lives on GCP from phase 0. The laptop is only the editor and test runner (VS Code + `gcloud` login). Docker on the laptop is optional: images are built by Cloud Build, so **no docker-compose**.
- A "walking skeleton" (hello-world API + UI deployed through the real CI/CD pipeline) is the first milestone, so deployment is never a last-minute surprise.
- All infrastructure is code (Terraform), so the whole environment can be rebuilt or torn down with one command.
- Config comes from environment variables and Secret Manager; the same code runs in dev and prod.

## 3. Architecture on GCP
```
GitHub --(push/tag)--> GitHub Actions (lint, types, tests, scans) --> Cloud Build --> Artifact Registry
                                                                                 |
                                                                                 v
User --HTTPS--> Cloud Run: ui (Streamlit) --> Cloud Run: api (FastAPI) --> Firestore (users, predictions, note cache, TTL 30d)
      (Google login / IAP)                            |--> Cloud Storage (model artifact, versioned)
                                                      |--> Secret Manager (API keys)
                                                      |--> LLM: Gemini API free tier (provider interface; Ollama/MedGemma = offline option)
                                                      |--> verifier + disclaimer --> response
Cloud Run Job (train) <-- Cloud Scheduler / manual --> Cloud Storage (raw, processed, models) + BigQuery (NHANES tables, experiment metrics, analytics)
Cloud Logging / Monitoring / Error Reporting + Budget alerts  (all services)
```
Only the XGBoost cascade produces predictions. The LLM only writes text from structured facts.

## 4. Service map (what runs where, cost posture)
| Need | GCP service | Free / cost note (verify) |
|---|---|---|
| Frontend | Cloud Run `ui` (Streamlit) | Always Free 2M requests, 180k vCPU-s, 360k GiB-s per month in free regions; set min-instances 0, max-instances 1 |
| Backend | Cloud Run `api` (FastAPI + Pydantic) | same free tier; private-by-default, called by ui with service identity |
| App DB | Firestore (Native) | Always Free 1 GB, 50k reads / 20k writes / 20k deletes per day ([source](https://aatayyab.wordpress.com/2026/06/26/google-cloud-free-tier-services-and-limits/)); TTL policy for retention |
| Analytics / audit warehouse | BigQuery | Always Free 1 TB queries + 10 GB storage; batch-load only (streaming inserts are billed) |
| Files: raw data, features, models | Cloud Storage (versioning on) | Always Free 5 GB in US regions |
| Cache | Firestore doc keyed by hash(inputs + model version) with TTL, plus in-process LRU | Memorystore/Redis is NOT free: avoided on purpose |
| Training | Cloud Run Jobs (containerised pipeline) | jobs free tier 240k vCPU-s + 450k GiB-s per month; Vertex AI custom training (~$0.22/h n1-standard-4, [source](https://www.nops.io/blog/vertex-ai-pricing/)) is the paid fallback |
| Experiment tracking / registry | BigQuery `experiments` table + versioned model manifest in GCS; Vertex AI Experiments/Model Registry as optional upgrade | keeps cost at zero |
| Scheduling | Cloud Scheduler (retrain / data refresh) | small free quota (verify) |
| Container images | Artifact Registry | 0.5 GB free — keep images small, delete old tags |
| Build | Cloud Build | 120 build-minutes/day free |
| Secrets | Secret Manager | 6 active secret versions, 10k accesses/month free |
| Auth | Google login via **direct IAP-on-Cloud-Run** (no Load Balancer — that old pattern was the actual cost driver; direct integration shipped Mar 2026, confirmed free, [docs](https://docs.cloud.google.com/run/docs/securing/identity-aware-proxy-cloud-run)). Firebase Auth (50k MAU free) as a simpler fallback | confirmed free 2026-09-27 |
| LLM | Gemini API free tier (Flash models, ~10-15 req/min, [limits](https://ai.google.dev/gemini-api/docs/rate-limits)); Vertex AI Gemini if a keyless, IAM-only setup is required (billed, pennies) | MedGemma on Vertex needs a paid GPU endpoint — not used |
| Observability | Cloud Logging, Monitoring, Error Reporting | free allotments cover this scale |
| IaC | Terraform, state in a GCS bucket | free |
| CI | GitHub Actions (checks) + Workload Identity Federation (no JSON keys) | verify free minutes for private repos |

Langflow: run on the laptop (pip/uv, not Docker) to prototype the note-writing flow and for demos; the final flow is rewritten in plain Python inside `api/llm` so it can be tested and verified. Never expose Langflow publicly.

## 5. Cost and account guardrails (do BEFORE creating resources)
- A billing account with a card is required. Official docs ([Free Cloud features](https://docs.cloud.google.com/free/docs/free-cloud-features), read 2026-09-26): $300 welcome credit valid 90 days, new users only (never a paying GCP/Maps/Firebase customer, no previous trial), no automatic charge when it ends. NOT covered by the credit: Gemini API in AI Studio, partner models. Trial limits: no GPUs, no quota increases. A blog claimed accounts opened after 2 Mar 2026 lose the credit; the official page shows no such rule, but the signup screen is the final proof.
- The credit expires after 90 days, but the project runs longer: after that, either upgrade to a paid account (Always Free limits continue, real spend is expected to stay near $0-5/month) or shut resources down. Plan the demo/viva date inside the 90 days when possible, and start the trial when phase 0 begins, not earlier.
- Research credits ($5,000) are for faculty/PhD — ask the mentor if the college qualifies.
- Budget alerts at 50/90/100% of about $5 (alerts do not cap spend), plus: Cloud Run max-instances 1, per-API quotas lowered, no GPUs, no Cloud SQL, no Memorystore, no always-on Vertex endpoints.
- Weekly habit: check Billing > Reports; `terraform destroy` for anything unused after the demo.

## 6. Engineering stack
Python 3.11 (`py`), pandas, scikit-learn, xgboost, lightgbm, imbalanced-learn, optuna, shap, conformal library (MAPIE or crepes, decide in phase 7), networkx, FastAPI, Pydantic v2, Streamlit, google-cloud-{storage,firestore,bigquery,secret-manager}, pytest, ruff, mypy, pip-audit, bandit, Trivy (image scan in CI; Artifact Analysis scanning is billed, verify), Terraform.

Repository layout: `data_preprocessing/ models/ explainability/ knowledge_graph/ api/ ui/ llm/ infra/ (terraform) tests/ docs/ notebooks/ .github/workflows/` + `pyproject.toml`, `requirements*.txt`, `.env.example`, `README.md`, `CLAUDE.md`, `PROJECT_PLAN.md`.

Knowledge layer: OKF bundle (markdown + YAML) of guideline facts with source links, loaded into NetworkX; stored in GCS and baked into the api image.

## 7. Security and safety checklist
- **Data:** public de-identified NHANES only; app stores no names/IDs; user-entered values kept only with opt-in, Firestore TTL 30 days; no real patient data anywhere; no HIPAA/DPDP compliance claim (student project).
- **Identity:** login required for ui; api private (IAM invoker = ui service account); roles clinician/admin.
- **Least privilege:** one service account per service with only the roles it needs; no owner/editor roles on runtime accounts; no downloaded JSON keys anywhere (WIF for CI).
- **Secrets:** Secret Manager; `.env` local only and gitignored.
- **Transport/abuse:** HTTPS by default on Cloud Run; CORS allow-list; app-level rate limiting; request size/timeouts; max-instances cap. (Cloud Armor is paid — skipped.)
- **Input:** Pydantic range/type validation, 422 with clear messages for NaN/out-of-range values.
- **LLM-specific:** prompt built only from structured facts (no user free text) to block prompt injection; temperature 0; output passes the verifier; disclaimer appended by code; no dosing/treatment orders, only "for physician review" suggestions. Free-tier Gemini data may be used by Google for improvement (verify) — acceptable only because no PHI is sent.
- **Supply chain:** pinned deps, pip-audit, bandit, Trivy, minimal non-root images.
- **Audit:** each prediction logs timestamp, model version, input hash, verifier verdict (Firestore + periodic batch load to BigQuery).
- **Fairness/robustness:** subgroup metrics (sex, age band, race/ethnicity), calibration plots, failure-case report.

## 8. Phases (must-have first)
| # | Deliverable | Tier | Status |
|---|---|---|---|
| 0-local | Local scaffolding: venv, requirements, pyproject, package layout, config, validators, API schemas, label/feature modules + 12 tests (done 2026-09-26; no GCP/GitHub needed) | must | done |
| 0-ui | React UI (frontend/): tokens, shell, primitives, 4 screens on mock API, DESIGN_PATTERNS.md, 11 Playwright tests + axe pass (done 2026-09-26; backend endpoints `/me /disclaimer /assessments /assessments/{id} /assessments/{id}/note /assessments/{id}/review /model/card /audit` still to build in api/) | must | done (mock) |
| 0-api | FastAPI backend (api/, models/base+placeholder, llm/note verifier): all UI endpoints, IAP/dev auth, roles, rate limit, security headers, version-guarded review, audit; 31 pytest + ruff + mypy + bandit clean; live UI<->API smoke test passes (done 2026-09-27). Placeholder model only; Firestore store + real IAP verification untested until GCP exists | must | done (placeholder model) |
| 1 | NHANES download (84 files, 2005-2018) + merge + labels + leakage-safe features: 39,492 adults; prevalence DM 17.4%, HTN 42.1%, CVD 11.3% (done 2026-09-27) | must | done |
| 2 | Baselines (LR, RF, LightGBM, XGBoost) + cascade + Optuna; test = cycle J 2017-18 (5,525 rows); bootstrap CIs. Strict macro AUROC: cascade 0.8156 [0.807,0.824] vs indep. XGB 0.8154 vs LR 0.805. Full mode 0.896 (DM 0.96 = leakage) | must | done |
| 3 | Probability-scale Shapley explanations per disease + direct/mediated CVD split (explainability/mediation.py) | must | done |
| 5 | Direct/mediated split; shares e.g. direct 78% / via DM 13% / via HTN 10% for a sample patient | novelty | done (needs validation study) |
| 5b | Explanation-stability study across NHANES cycles (`scripts/evaluate_explanation_stability.py`, `explainability/stability.py`, 17 tests; `reports/explanation_stability.json` and `reports/explanation_stability_disjoint.json`). Strict-mode XGBoost cascades (tuned params) trained on three windows (2005-08, 2009-12, 2013-16; 15 inputs, `VIGOROUS_ACTIVITY`/`ALCOHOL_12PLUS` dropped because NHANES did not collect them in cycle D / J), every model explaining the same 120 complete-case adults of the unseen cycle J. Distances between explanations (global driver ranking, top-3, per-patient attribution rank, top-1, CVD direct/mediated shares) are compared within a window (retraining noise) vs across windows, with a permutation test on model labels (5000 permutations, 13 metrics, Bonferroni bar 0.0038). **Run 1** (5 models/window, independent 50% subsamples of 5,415 rows): cross > within in 8 of 13 metrics (p <= 0.0014) — NOT evidence of drift: same-window models share about half their training rows and cross-window models none, so the floor is biased low, and the two windows furthest apart (2005-08 vs 2013-16) were often closer than the adjacent pairs. **Run 2** (4 models/window, disjoint 25% chunks of 2,707 rows, no shared rows): cross ≈ within in 12 of 13 metrics (p 0.16-0.93); only `hypertension_top3` gave p = 0.041, which does not survive correction for 13 tests (and that metric moves in steps of 1/3). Reading: no detectable change between 2005-2016 and 2017-18 in which features drive this model's predictions or in the CVD direct/mediated split. This is an absence of detected drift, not proof of stability: with small models the retraining-noise floor is large (within-window distances 0.13-0.35 in run 2), so only a sizeable drift would show; one model family, one reference cycle, 4-5 models per window. AUROC on cycle J was 0.80-0.82 whichever window trained the model. Stable explanations do not validate the direct/mediated split: it stays a model-based estimate, not a causal one | novelty | done (the MIMIC-IV transfer in the original stretch goal was not attempted: needs credentialed access) |
| 6 | Note verifier (structured claims, exact check vs model output, dosing filter) + real LLM writer (`GroqNoteWriter`, falls back to `TemplateWriter` on any error; verified live 2026-11-10) | novelty | done |
| 6b | Note writer/verifier evaluation. (a) `scripts/evaluate_note_writer.py` (needs a Groq key; 80 synthetic patients, trained model, 2026-11-11): Groq produced 1970 claims, 0 flagged by the verifier (rule of three: true flag rate < ~0.15%, 95%), 2/80 calls failed (1 connection error, 1 free-tier 429), median latency 11.6s / p95 30.6s — which exposed that the old 10s production timeout would have fallen back to `TemplateWriter` on 68% of requests; production default is now 45s / 0 retries (`GROQ_TIMEOUT_S`, `GROQ_MAX_RETRIES`, optional `GROQ_REASONING_EFFORT`, none of the new settings re-measured against Groq yet). The run's 10 notes with one fewer claim than the template may just be 2 vs 3 advice claims (the prompt allows 2-3) — the original file stored no claims, so the eval now records per-note claim lists and separates structured omissions from advice count. A 0-flag result does not show the verifier works. (b) `scripts/evaluate_verifier_catch.py` (offline, `llm/adversarial.py`, 4293 synthetic known-bad probes over 200 assessments): 100% caught for wrong numbers, wrong/fabricated/not-top-3 drivers, flipped direction, malformed claims, explicit dosing and a constructed guideline-contradicting mediator claim; **0% for implicit treatment orders** ("Begin metformin therapy now" — the `FORBIDDEN` regex needs a number or the words dose/prescribe/start taking); **100% false positive for benign advice containing a trigger word** ("daily dose of brisk walking", "2 units of alcohol per week"); free-text overclaiming, false reassurance, wrong-section and duplicate claims all pass (no rule exists). Probes are authored by us: rates describe those defect classes, not what an LLM would emit | novelty | done. Follow-up: dosing regex replaced by drug-aware `treatment_violation()`; re-measured on 4693 probes: in-scope catch 100%, benign-control false positives 0/1000 (the new probe phrases were written with the fix, so not independent); a further round added diagnosis/reassurance/risk-contradiction rules plus section and duplicate checks (5098 probes, in-scope catch 100%, controls 0/1000 false positives; paraphrased overclaiming and wrong medical advice still pass, 400/400, and cannot be fixed by pattern rules). `Note.writer` added so fallbacks are visible in the UI |
| 7 | Conformal sets (alpha 0.1): test coverage DM 0.895, HTN 0.910, CVD 0.877; joint 0.741 (>= 0.70 Bonferroni); uncertain rate 35-44% | novelty | done |
| 8 | OKF bundle: 18 notes, loader, graph, 9 tests; ADA/ACC-AHA pages unreachable (403) so some thresholds only CDC/NHLBI-sourced; all notes `needs_clinician_review`. Wired into the note verifier: mediator driver claims (Diabetes/Hypertension (predicted) -> CVD) are checked against the graph's documented direction, and pathway claims require the graph to support the relationship. Raw clinical features (BMI, Age, ...) are deliberately NOT checked directionally — empirically their per-patient SHAP sign legitimately disagrees with the population-level relationship due to feature correlation (see comment above `MEDIATOR_ENTITY` in `llm/note.py`). Fails open if the bundle breaks | novelty | done |
| 1b | Boruta feature selection + SMOTE balancing (`data_preprocessing/selection.py`), added as an extra comparison model `xgboost_boruta_smote` in strict mode | spec (Phase 1) | done — did not beat plain XGBoost; reported honestly, not hidden |
| 1c | Expanded feature set: race/ethnicity, education, income-to-poverty ratio, vigorous physical activity, alcohol use (new NHANES components PAQ/ALQ + DEMO fields; `nhanes.py` recode(), `features.py`). Genuinely raised strict-mode macro AUROC 0.816→0.825. Also added CatBoost and a logistic-regression stacking ensemble (`stack_ensemble` in `train.py`) as further comparisons — stacking is now (marginally) the best model | accuracy | done |
| 1d | Live product extended to match: `PatientInput` gained 5 optional fields (`common/schemas.py`), mapped through `models/trained.py`, exposed in the React form as an "Optional: socioeconomic and lifestyle" section (`AssessScreen.tsx`) — so real users, not just the offline research comparison, benefit from the accuracy gain | product | done |
| 1e | Extended inputs (2026-12-18): family history (2), pulse, blood chemistry (7), blood count (4), urine albumin/creatinine ratio (alcohol input removed, CDC chemistry harmonisation for 2017-18, weighted conformal calibration, paired PICO comparison, training-only input selection); `data_preprocessing/nhanes.py` + `features.py` (`CORE_FEATURES`, `EXTENDED_FEATURES`, `NEVER_FEATURES` incl. serum glucose), schema/API/React form/Help glossary, retrain + repackage, `scripts/evaluate_input_ablation.py`, Colab notebook. Strict macro AUROC 0.824→0.856. | gain request | done — stability study and verifier probes re-run with the final model |
| 0-ux | Settings screen (identity, mode, dev-mode role switch via `POST /auth/dev-login` cookie, no more `?role=` URL hack) + Help & glossary screen (plain-language explanation of every patient field, risk badge, explanation term and evidence metric, for non-clinical readers) + info tooltips on jargon-heavy form fields (BMI, HbA1c, LDL, ...). Found and fixed 2 real bugs while building this: a strict-mode a11y ambiguity from an over-specific tooltip label, and a genuine keyboard-accessibility gap in `TabShell`'s scrollable region (axe `scrollable-region-focusable`) that also affects the assessment detail drawer. 66 pytest (was 60) + 17 mock e2e (was 13) + 2 live e2e (was 1), all green | must | done |
| 0-git | GitHub repo (private, Kavinhbn/Fin_project) initialized, pushed, CI added (.github/workflows/backend.yml, frontend.yml — ruff/mypy/pytest/bandit/pip-audit + npm build/playwright), README.md written. First CI run green on both workflows (2026-09-27) | must | done |
| 0a | ~~GCP project, billing alerts, Terraform base~~ — superseded, see Infrastructure pivot above | must | dropped |
| 0b | Real login (`AUTH_MODE=password`, bcrypt + JWT cookie, seeded accounts, `LoginScreen.tsx`) + Postgres persistence (`PostgresRepository`/`users` table, Neon free tier) + real LLM writer (Groq, verified live) — replaces the GCP walking-skeleton milestone | must | done (code); `render.yaml` + `version.json`/`GET /version` written (Blueprint passes Render's JSON schema; never deployed); Render/Vercel accounts and the actual deploy still todo |
| 1 | NHANES download -> GCS raw; labels; leakage-safe features -> BigQuery/GCS | must | todo |
| 2 | Baselines + XGBoost + chain, Optuna, metrics with CIs (Cloud Run Job) | must | todo |
| 3 | TreeSHAP global/local per disease | must | todo |
| 4 | API `/predict /explain /note` + Streamlit UI + LLM note + disclaimer | must | todo |
| 5 | Direct/mediated SHAP | novelty | todo |
| 6 | Narrative verifier | novelty | todo |
| 7 | Conformal sets + abstention | novelty | todo |
| 8 | OKF knowledge bundle + GraphRAG | novelty | todo |
| 9 | Hardening: auth, monitoring, load test, cost review, model card | must | todo |
| 10 | MIMIC-IV transport study (needs PhysioNet credentialing) | stretch | todo |
| 11 | Paper + report + viva prep | must | todo |

Passing bar: 0-4, 9, 11 plus at least phase 5 or 6.

## 9. Engineering workflow
- `main` protected; feature branches; small commits (git init pending); PRs even when solo.
- Per-phase done = code + type hints + docstrings + tests + metrics row in BigQuery `experiments` + this table updated + memory log updated.
- Seeds fixed (numpy, sklearn, xgboost); versions pinned; data hash recorded per run.
- Tests: unit (validators, features, chain order), API integration (test client + Firestore emulator), metric-floor regression test, verifier tests (known-bad sentences must be blocked).
- Docs: README, `docs/architecture.md`, `docs/model_card.md` (intended use, limits, metrics, ethics), runbook (deploy, rollback, teardown).
- Release: tag -> build -> deploy to `api-dev`; manual promote to `api-prod`; rollback = redeploy previous revision.

## 10. Decisions (user, 2026-09-26; #4-5 superseded 2026-10-24, see Infrastructure pivot)
1. GitHub repo: **private**.
2. College stack/report format: **no requirement**.
3. Frontend: **React** (replaces Streamlit; see change below).
4. ~~Auth: Google login via IAP~~ → real password login (bcrypt + JWT), no GCP available.
5. ~~Budget: stay within the $300 trial credit~~ → free tiers only (Neon, Render, Vercel, Groq); no GCP trial was ever started.

Change from React: `ui` = React (Vite + TypeScript + Tailwind) built to static files and served from Cloud Run (nginx container) or Firebase Hosting (free tier, verify); it calls the FastAPI `api`. Charts: Recharts or Plotly.js for SHAP waterfall/bar. IAP protects the service (verify IAP-on-Cloud-Run setup: needs OAuth consent screen + allow-listed Google accounts; add mentor/examiner emails for the demo). Streamlit remains only as a throwaway internal prototype tool if useful. React adds work: budget extra time in phase 4 and keep the UI to 4 screens (input form, risk dashboard, explanation, note).

## 11. Budget estimate (rough; verify with the Pricing Calculator)
Expected cost inside Always Free limits: about $0. Worst realistic case (Cloud Run above free tier, Cloud Build overage, small Vertex training run, Gemini via Vertex): a few dollars. The $300 credit covers this many times over; the only real risk is forgetting a paid resource (GPU endpoint, Cloud SQL) running for weeks. Guardrails in section 5 address that.
