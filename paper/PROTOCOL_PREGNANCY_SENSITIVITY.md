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
