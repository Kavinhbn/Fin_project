# Protocol: a model trained for adults who do not know they are ill (screening model)

Written and committed BEFORE any screening model is fitted or scored. Date: 2026-12-22.

## Why

The shipped model is trained to recognise disease in all adults, including adults who already know they have it. It finds adults who do NOT know they are ill less well: AUROC 0.836 for diabetes and 0.807 for hypertension, against 0.886 and 0.847 for adults already diagnosed (`reports/screening_reliability_20261220_154542.json`, leave-one-cycle-out on 2005-2016). Screening is used on adults without a diagnosis. A model trained only on those adults answers the question that screening asks. We have not tried this: a search of the earlier scripts and protocols found no screening-trained model. Eight new groups of inputs did not help (`reports/new_inputs_20261220_155134.json`), so the only thing changed here is whom the model learns from.

## Design

- Data: cycles D-I only (33,967 adults). Cycle J, 2021-23, 1999-2004 and the Korean survey are not read.
- Leave-one-cycle-out: each of the six cycles is held out in turn.
- "Knows": diabetes = told by a doctor (DIQ010), or on insulin (DIQ050) or diabetes pills (DIQ070); hypertension = told by a doctor (BPQ020) or on blood-pressure medicine (BPQ040A). The same definition as `scripts/analyze_new_inputs.py::told_by_doctor`. These answers are used only to choose training rows and the evaluation group, never as inputs.
- Evaluation group, per disease: adults who do not know they have it. Among them a case is an adult whose measurements show the disease (an undiagnosed case) and a non-case has none. Same as the earlier table. Diagnosed adults are left out of the evaluation, and of the training for model B.
- Model A (shipped design): the strict cascade fitted on every adult of the other five cycles, predictions of its diabetes and hypertension heads.
- Model B (screening): one XGBoost per disease with the same parameters (`reports/best_params.json`) and the same strict inputs (no glucose or HbA1c for diabetes, no blood pressure for hypertension), fitted only on adults of the other five cycles who do not know they have that disease, label = measured disease.
- Score: AUROC of undiagnosed cases against non-cases, predictions pooled over the six held-out cycles; paired bootstrap difference B minus A with 1,000 resamples (the same resamples for both models). Also reported: the share of undiagnosed cases found in the highest-scoring 20% and 10% of the evaluation group, and the AUROC difference in each held-out cycle.

## Statement fixed now

For a disease, B is called better than A only if all three hold: the 95% interval of the pooled AUROC difference lies above zero; the difference is at least +0.010; and B is at least as good as A in at least five of the six held-out cycles. Reported either way, for diabetes and for hypertension separately. CVD is not part of this test: its label is self-report only, so there is no undiagnosed CVD to find.

## What a pass would and would not mean

A pass would justify a separate screening mode for adults who tell the system they have no diagnosis, and a single scoring of that model on cycle J (a comparison set) under its own written rule. It would not change the shipped model. A fail is reported as a fail. Limits stated now: "undiagnosed" rests on what adults reported and one measurement; the use needs the adult to say they have no diagnosis; no survey weights.

## Output

`scripts/evaluate_screening_model.py` writes `reports/screening_model_<stamp>.json`; refuses to overwrite `--out`; `--quick` is not reportable.
