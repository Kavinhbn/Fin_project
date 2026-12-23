# Protocol: do SHAP and LIME agree on our model? (written before scoring)

Date: 2026-12-23. Script: `scripts/colab_shap_vs_lime.py` (Google Colab, public NHANES only).

The project brief names SHAP and LIME; only SHAP is built into the app. This check measures how far LIME would agree with SHAP on the shipped model. It adds nothing to the app.

## Setup

- Model: the shipped strict cascade, probability scale.
  - Diabetes and hypertension are explained through their own heads; CVD through the whole cascade, as in the app.
- Patients: 200 random 2017-18 adults (seed 42). Missing values are filled with the training median, and both methods explain the same filled row. LIME cannot handle blanks; this is a deviation from the app, which keeps blanks.
- SHAP: permutation SHAP as in the app (8 permutations, 50 background rows from the bundle). It is run twice, with seeds 0 and 1, to measure its own stability.
- LIME: tabular LIME (regression mode on the probability, 2,000 samples, default discretisation, training background from the bundle), also run twice with seeds 0 and 1.

## Reported (per disease, mean over patients with a 1,000-resample bootstrap interval; no pass/fail)

1. Top-5 overlap (Jaccard) between SHAP and LIME.
2. Spearman correlation of absolute attributions over the head's inputs.
3. Sign agreement on SHAP's top 5.
4. Self-stability: top-5 Jaccard between two runs of the same method (SHAP vs SHAP, LIME vs LIME).

`--quick` numbers are not reportable.

## Amendment 1 (2026-12-23, before any number was produced)

- The first Colab run stopped while loading the committed model bundle: it was saved with different (newer) pandas/scikit-learn versions than Colab provides.
- No result was computed.
- The shipped model (and, for the yardstick, the screening model) is now refitted on 2005-2016 with the identical recipe of `models/package.py` / `models/package_screening.py`.
- Nothing else changes.
