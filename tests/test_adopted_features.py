"""The strict model uses the blank-aware + 60+ uncertain sets (adopted after cycle J was scored, see config.py) and offers the separate
screening estimate. The placeholder, full mode and an old bundle keep working unchanged."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from api.service import create_assessment
from api.store import InMemoryRepository
from common.config import BLANK_INPUTS_ADJUSTED_NOTICE, BLANK_INPUTS_NOTICE, SCREENING_NOTICE
from common.schemas import CreateAssessmentRequest, PatientInput
from models.conformal_masked import pattern_of_row
from models.trained import TrainedRiskModel, patient_row

pytestmark = pytest.mark.skipif(
    not (Path("models/artifacts/strict/bundle.joblib").exists() and Path("models/artifacts/full/bundle.joblib").exists()),
    reason="run `python -m models.train` and `python -m models.package` first",
)

COMPLETE = PatientInput(
    age=58, sex="male", bmi=31, sbp=148, dbp=92, fasting_glucose=105, hba1c=6.6, total_cholesterol=200, hdl=45, ldl=120,
    triglycerides=150, smoker=True, race_ethnicity=3, education=4, income_ratio=2.0, vigorous_activity=False,
    family_history_heart_attack=False, family_history_diabetes=True, pulse=70, creatinine=0.9, uric_acid=5.5, alt=25, ast=22,
    ggt=30, albumin=4.2, bun=14, wbc=6.5, hemoglobin=14.5, platelets=250, rdw=13.0, urine_acr=10)
SPARSE = PatientInput(age=58, sex="male", bmi=31)


@pytest.fixture(scope="module")
def model() -> TrainedRiskModel:
    m = TrainedRiskModel.load()
    assert m is not None
    return m


def test_the_strict_bundle_carries_the_recalibrated_sets_and_says_they_were_adopted_after_the_fact(model):
    bundle = model.bundles["strict"]
    assert "conformal_masked" in bundle and "conformal" in bundle          # the old sets stay as the fallback
    assert "post hoc" in str(bundle["conformal_masked_info"]).lower()
    assert "conformal_masked" not in model.bundles["full"]                  # strict mode only


def test_strict_uses_the_recalibrated_sets_and_full_mode_does_not(model):
    assert model.predict(SPARSE, "strict").uncertainty_adjusted_for_blanks is True
    assert model.predict(SPARSE, "full").uncertainty_adjusted_for_blanks is False


def test_a_complete_record_is_scored_with_the_complete_pattern_and_the_age_cell(model):
    bundle = model.bundles["strict"]
    x = patient_row(COMPLETE, list(bundle["background"].columns))
    assert pattern_of_row(x.iloc[0].to_dict()) == 0
    want = bundle["conformal_masked"].is_uncertain(bundle["model"].predict_proba(x), 0, np.array([58.0]))
    got = model.predict(COMPLETE, "strict")
    assert {d: r.uncertain for d, r in got.risks.items()} == {d: bool(v[0]) for d, v in want.items()}


def test_without_the_recalibrated_sets_the_model_falls_back_to_the_old_ones(model):
    old = {m: dict(b) for m, b in model.bundles.items()}
    del old["strict"]["conformal_masked"]
    out = TrainedRiskModel(old).predict(SPARSE, "strict")
    assert out.uncertainty_adjusted_for_blanks is False
    assert out.screening == {}


def test_blank_inputs_get_wider_caution_text_matching_what_the_server_actually_did(model):
    repo, user = InMemoryRepository(), type("U", (), {"email": "t@example.org"})()
    a = create_assessment(repo, model, user, CreateAssessmentRequest(input=SPARSE, mode="strict"))
    assert a.completeness_note == BLANK_INPUTS_ADJUSTED_NOTICE and "not independent" in a.completeness_note
    b = create_assessment(repo, model, user, CreateAssessmentRequest(input=SPARSE, mode="full"))
    assert b.completeness_note == BLANK_INPUTS_NOTICE
    c = create_assessment(repo, model, user, CreateAssessmentRequest(input=COMPLETE, mode="strict"))
    assert c.completeness_note is None


def test_no_screening_estimate_unless_the_adult_has_no_known_diagnosis(model):
    for patient in (SPARSE, SPARSE.model_copy(update={"known_diabetes": True, "known_hypertension": None})):
        assert model.predict(patient, "strict").screening == {}


def test_screening_estimate_is_given_only_for_the_disease_with_no_known_diagnosis(model):
    one = model.predict(SPARSE.model_copy(update={"known_diabetes": False, "known_hypertension": True}), "strict")
    assert set(one.screening) == {"diabetes"}
    both = model.predict(SPARSE.model_copy(update={"known_diabetes": False, "known_hypertension": False}), "strict")
    assert set(both.screening) == {"diabetes", "hypertension"} and all(0 <= v <= 1 for v in both.screening.values())
    assert model.predict(SPARSE.model_copy(update={"known_diabetes": False}), "full").screening == {}   # strict mode only


def test_screening_estimate_ranks_a_sicker_looking_adult_higher_and_does_not_change_the_main_estimate(model):
    well = PatientInput(age=27, sex="female", bmi=22, known_diabetes=False, known_hypertension=False)
    ill = PatientInput(age=68, sex="male", bmi=34, known_diabetes=False, known_hypertension=False)
    lo, hi = model.predict(well, "strict"), model.predict(ill, "strict")
    assert all(hi.screening[d] > lo.screening[d] for d in ("diabetes", "hypertension"))
    plain = model.predict(ill.model_copy(update={"known_diabetes": None, "known_hypertension": None}), "strict")
    assert {d: r.probability for d, r in hi.risks.items()} == {d: r.probability for d, r in plain.risks.items()}


def test_the_service_attaches_the_screening_caution_only_with_a_screening_estimate(model):
    repo, user = InMemoryRepository(), type("U", (), {"email": "t@example.org"})()
    with_s = create_assessment(repo, model, user, CreateAssessmentRequest(
        input=SPARSE.model_copy(update={"known_diabetes": False}), mode="strict"))
    assert set(with_s.screening) == {"diabetes"} and with_s.screening_note == SCREENING_NOTICE
    without = create_assessment(repo, model, user, CreateAssessmentRequest(input=SPARSE, mode="strict"))
    assert without.screening == {} and without.screening_note is None


def test_the_screening_bundle_records_the_scored_numbers_and_its_calibration_check():
    import joblib
    path = Path("models/artifacts/screening/bundle.joblib")
    if not path.exists():
        pytest.skip("run `python -m models.package_screening` first")
    card = joblib.load(path)["card"]
    assert card["stage2_cycle_J_once"]["diabetes"]["difference_B_minus_A"] == pytest.approx(0.0208, abs=1e-4)
    assert card["stage2_cycle_J_once"]["hypertension"]["difference_B_minus_A"] == pytest.approx(0.0298, abs=1e-4)
    assert card["calibration_check_cycle_J"]["diabetes"]["ece_on_cycle_J"] < 0.02
