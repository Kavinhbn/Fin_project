# Protocol: does leaving pregnant women in the data change the model? (written before scoring)

Date: 2026-12-23. Script: `scripts/evaluate_pregnancy_exclusion.py`. Prompted by TRIPOD+AI item 6b (eligibility). Our pipeline never excluded pregnancy.

## Why it could matter

- Pregnancy lowers blood pressure and HbA1c in mid-pregnancy and changes some blood tests.
- The NHANES diabetes question already excludes diabetes "during pregnancy".
- Pregnancy is identified by `RIDEXPRG` = 1 (positive test or self-report at the exam). Codes 2 (not pregnant) and 3 (could not be determined) are kept as non-pregnant, and the number of 3s is reported.

## Arms (strict mode, shipped hyper-parameters, nothing tuned)

- **A, shipped**: the committed strict cascade (trained on 2005-2016 including pregnant women).
- **B, excluded**: the same cascade refitted on 2005-2016 without pregnant women.

Both are scored on 2017-18 adults who are not pregnant (the comparison set). The shipped model's scores on the 55 pregnant women of 2017-18 are reported separately, with the caution that they are very few.

## Pre-set rule

- **No material effect** if the paired macro AUROC difference B minus A has a 95% interval (1,000 resamples) that includes zero, or its absolute size is below 0.005. In that case the shipped model stays, and the paper states "pregnant women were included; excluding them did not change performance (difference X, interval Y)".
- Otherwise the paper reports the difference. Any model change would need its own decision; this protocol changes nothing.
- Calibration (ECE) for both arms is reported per disease.

## Result (scored once, 2026-12-23, `reports/pregnancy_sensitivity_20261223_164133.json`)

- Pregnant adults:
  - Training: 653 (2005-06 alone 336, when NHANES oversampled pregnant women).
  - 2017-18: 55.
  - Code 3 (could not be determined): 501 in training and 89 in 2017-18, kept as non-pregnant.
- On 5,470 non-pregnant 2017-18 adults: A 0.8556, B 0.8554. **B minus A -0.0003, interval -0.0013 to +0.0007. No material effect; the shipped model stays.**
- ECE for A / B:

  | | Diabetes | Hypertension | CVD |
  |---|---|---|---|
  | A | 0.014 | 0.015 | 0.011 |
  | B | 0.016 | 0.018 | 0.008 |

- The 55 pregnant women of 2017-18 have only 4 / 3 / 1 cases, too few to judge performance. The shipped AUROCs (0.69 / 0.74 / 0.43) are unreliable. **The tool is not validated for pregnancy, and the paper and app should say so.**
