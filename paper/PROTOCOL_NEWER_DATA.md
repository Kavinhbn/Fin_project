# Protocol: let the model learn from every US NHANES year (written before scoring)

Date: 2026-12-23. Owner decision: "let the model learn from every data" (chat, 2026-12-23). This knowingly changes an earlier rule of ours: cycles A-C (1999-2004) and L (2021-23) were "spent" for model changes. This protocol says how the change is tested and what it costs.

## Question

Does a model that also learns from newer and older years (1999-2004, 2017-18, 2021-23) beat the shipped model (2005-2016 only) on recent adults?

## Data

| Cycles | Years | Role here |
|---|---|---|
| A-C | 1999-2004 | Extra training data (HDL and creatinine measured differently; family history and vigorous activity not asked; HbA1c instrument differs, which affects labels) |
| D-I | 2005-2016 | Training data, as now |
| J | 2017-18 | Extra training data. The 2017-March 2020 pre-pandemic files (P) are NOT used: CDC renumbered their IDs so the 2019-20 adults cannot be separated from the 2017-18 ones, and the diagnostic run below shows that about 10% more same-survey data would add roughly 0.0005 |
| L | 2021-23 | Split in two halves by survey cluster (pairs of SDMVSTRA and SDMVPSU), seed 42. Each half is test data for models that learned from the other half |
| KNHANES | Korea | **Never used for training.** The KDCA pledge is analysis only, and the repository is public |

## Arms (same hyper-parameters as `reports/best_params.json`, no re-tuning, strict mode is primary, same 27 inputs)

- **A, shipped**: the committed strict cascade (trained on D-I).
- **B, every year**: cascade trained on A-C + D-I + J + the other half of L.
- **B-noAC**: as B without A-C. This only decides whether the older years stay in the final training set.

Every L adult is scored once by A and once by each arm, using the model that did not see their half.

## Pre-set rules for adopting B (all must hold, on all L adults pooled)

1. Macro AUROC of B minus A: the 95% paired bootstrap interval (1,000 resamples) lies above zero.
2. No disease's AUROC is lower for B than for A by more than 0.005.
3. Calibration: B's expected calibration error is not worse than A's by more than 0.01 for any disease.
4. "Uncertain" sets:
   - Cross-conformal sets are built from B's own training out-of-fold scores, weighted toward the other L half's unlabeled features.
   - Coverage on the test half must be >= 0.88 for each disease, and not lower than A's (shipped re-weighted sets) by more than 0.02.

Older years: keep A-C in the final training set unless B-noAC minus B has a 95% interval above zero, meaning the older years hurt.

## If adopted

- Refit strict and full bundles on every year (A-C if kept, D-I, J, all of L), version `xgb-cascade-nhanes-v2`:
  - thresholds from out-of-fold predictions;
  - conformal and blank-aware sets weighted toward cycle L's features;
  - screening model refit on all adults without a known diagnosis.
- The model card shows the numbers of this test, labelled as such. The old version stays in git history, and the API's `model_version` tag tells which version answered.

## Costs, stated now

- Cycle L was already scored once (2026-12-19) and used for comparisons. This is a second use, for one pre-specified change with nothing tuned.
- A split inside one cycle is easier than a test on future years.
- After adoption, **no untouched US data remain** for the new model. Its expected accuracy on future years is the number from this test, which is conservative because each arm learned from half of L.
- The paper's earlier results (2017-18 test, 2021-23, 1999-2004, Korea) remain results of the shipped v1 model and must be described that way.

## Diagnostic run before this protocol

`scripts/evaluate_data_curve.py` (cycle J as a comparison set, no model change): learning curve, recency windows, and D-I plus A-C. Its report is cited beside this test, not used to choose anything in it.

Result of that diagnostic (`reports/data_curve_20261223_134846.json`, macro AUROC on J):
- 50% / 75% / 100% of D-I scored 0.8536 / 0.8551 / 0.8560.
- The newest cycle alone (I) scored 0.8461.
- D-I plus A-C scored 0.8571 (+0.0011, interval -0.0001 to +0.0021).

So the model is near its data ceiling for this survey era, and any gain from B on cycle L would have to come from learning 2021-23's own measurement era, not from quantity.

## Result (scored once, 2026-12-23, `reports/newer_data_20261223_140114.json`)

| On all 7,751 adults of 2021-23 | Macro | Diabetes | Hypertension | CVD |
|---|---|---|---|---|
| A, shipped (2005-2016) | 0.8291 | 0.848 | 0.807 | 0.832 |
| B, every year (1999-2018 + other half of 2021-23) | 0.8318 | 0.853 | 0.806 | 0.836 |
| B without 1999-2004 | 0.8324 | 0.853 | 0.808 | 0.837 |

- **Rule 1, passed.** B minus A is +0.0027, interval +0.0010 to +0.0042.
- **Rule 2, passed.** Hypertension is -0.001, within the 0.005 bar.
- **Rule 3, passed.** ECE for A / B:

  | | Diabetes | Hypertension | CVD |
  |---|---|---|---|
  | A | 0.011 | 0.017 | 0.050 |
  | B | 0.018 | 0.018 | 0.018 |

  CVD calibration improved a lot: A over-predicts CVD on 2021-23.
- **Rule 4, FAILED.** Coverage for A / B:

  | | Diabetes | Hypertension | CVD |
  |---|---|---|---|
  | A | 0.927 | 0.916 | 0.886 |
  | B | 0.904 | 0.910 | 0.895 |

  Every B value is above 0.88, but diabetes falls by 0.023, more than the 0.02 bar. It fails because A over-covers, which is the same pattern as statement 3 of the blank-aware protocol.
- Older years: B-noAC minus B is +0.0006 (interval -0.0006 to +0.0019). They neither help nor hurt, so they would stay.

**Decision by the pre-set rules: B is NOT adopted. The shipped v1 model stays.** We are not adopting it after the fact. One post-hoc adoption is already on record (the blank-aware sets), and the gain (+0.003) is too small to justify a second.

What it shows:
- Learning from every US year adds about 0.003 on 2021-23 and fixes CVD calibration there.
- The learning curve is flat.
- The model is at its data and input ceiling for this survey.
