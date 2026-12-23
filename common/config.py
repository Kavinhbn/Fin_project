"""Project-wide constants: seeds, target names and plausible clinical ranges."""
from __future__ import annotations

import math
import random

import numpy as np

SEED: int = 42

TARGETS: tuple[str, ...] = ("diabetes", "hypertension", "cvd")

# Plausible physiological ranges (min, max) for adult inputs. Values outside are rejected.
CLINICAL_RANGES: dict[str, tuple[float, float]] = {
    "age": (18, 110),
    "bmi": (10, 80),
    "sbp": (60, 260),
    "dbp": (30, 150),
    "fasting_glucose": (30, 600),
    "hba1c": (3, 20),
    "total_cholesterol": (50, 500),
    "hdl": (10, 150),
    "ldl": (10, 400),
    "triglycerides": (20, 2000),
    "income_ratio": (0, 5),  # ratio of family income to the federal poverty line, NHANES caps at 5
    # Extended inputs (all optional). Bounds are wide on purpose: the NHANES 2005-2018 extremes sit inside them.
    "pulse": (30, 220),            # beats/min
    "creatinine": (0.1, 20),       # mg/dL
    "uric_acid": (0.5, 20),        # mg/dL
    "alt": (1, 2000),              # U/L
    "ast": (1, 2000),              # U/L
    "ggt": (1, 3000),              # U/L
    "albumin": (1.0, 6.5),         # g/dL (serum)
    "bun": (1, 150),               # mg/dL (blood urea nitrogen)
    "wbc": (0.5, 500),             # 1000 cells/uL
    "hemoglobin": (4, 25),         # g/dL
    "platelets": (2, 1500),        # 1000 cells/uL
    "rdw": (8, 40),                # % (red cell distribution width)
    "urine_acr": (0, 50000),       # mg/g (urine albumin/creatinine ratio)
}

# NHANES-coded categorical fields (kept as small integer codes to match the training data).
RACE_ETHNICITY_OPTIONS: dict[int, str] = {
    1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
    4: "Non-Hispanic Black", 5: "Other / multiracial",
}
EDUCATION_OPTIONS: dict[int, str] = {
    1: "Less than 9th grade", 2: "9th-11th grade", 3: "High school graduate / GED",
    4: "Some college or AA degree", 5: "College graduate or above",
}

# Shown when whole groups of inputs are left blank. The numbers come from reports/missing_inputs_20261222_164118.json
# (paper Table 22): with inputs blank, coverage of the 90% sets fell as low as 0.86 and the "uncertain" share did not rise reliably.
BLANK_INPUTS_NOTICE: str = (
    "Some inputs were left blank (see the list). The model still answers, but its \u201cuncertain\u201d flag and its 90% "
    "reliability figure were checked on complete records only; with inputs blank, tests found the reliability can drop below "
    "90% and the flag may not react. Treat the flag with extra caution."
)

# Used instead of BLANK_INPUTS_NOTICE when the strict model's \u201cuncertain\u201d sets were recalibrated for the blank input groups
# (models/conformal_masked.py; adopted AFTER cycle J was scored, with one pre-set criterion missed by 0.003: see
# paper/PROTOCOL_MASK_AWARE_CONFORMAL.md, Decision record).
BLANK_INPUTS_ADJUSTED_NOTICE: str = (
    "Some inputs were left blank (see the list). The model still answers, and its \u201cuncertain\u201d flag was recalibrated for the "
    "inputs that are missing, which kept its reliability near 90% in our tests on 2017-18 adults. That check is not independent, and "
    "inputs that are only partly filled in were not tested. Accuracy is lower with fewer inputs."
)

# Shown when the record says the patient is pregnant. reports/pregnancy_sensitivity_20261223_164133.json: the 55 pregnant women of the
# 2017-18 test set had too few cases (4 / 3 / 1) to judge performance, so the model is not validated in pregnancy.
PREGNANCY_NOTICE: str = (
    "Not validated in pregnancy. Pregnancy changes blood pressure, HbA1c and other blood tests, and too few pregnant women were in our "
    "test data to check the model for them. Do not rely on these estimates during pregnancy."
)

# Shown with the screening estimate (models/screening.py).
SCREENING_NOTICE: str = (
    "Screening estimate for adults who do not already know they have the disease: the chance that measurement would find it. It comes "
    "from a separate model trained only on such adults (NHANES 2005-2016). In tests it ranked these adults better than the main model "
    "(AUROC +0.02 to +0.03, again on 2017-18). On 2017-18 adults its probabilities were close for diabetes but a little low for high blood "
    "pressure. It has no \u201cuncertain\u201d flag and has not been tested on hospital patients."
)

DISCLAIMER: str = (
    "This output comes from an assistive Decision Support Tool. It is not a diagnosis and "
    "requires review and sign-off by a licensed physician."
)


def percent(probability: float) -> int:
    """Whole-number percent with .5 rounded UP, exactly like the UI's Math.round.

    Python's round() sends .5 to the nearest even number (0.345 -> 34 but 0.355 -> 36), while the React cards round
    .5 up (0.345 -> 35), so a card and the note about the same assessment could differ by one point.
    """
    return math.floor(probability * 100 + 0.5)


def set_global_seed(seed: int = SEED) -> None:
    """Fix random seeds for python and numpy (xgboost/sklearn take random_state=seed)."""
    random.seed(seed)
    np.random.seed(seed)
