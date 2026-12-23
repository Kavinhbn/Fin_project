"""An assessment records which groups of inputs the clinic left blank and carries the caution for them (no model numbers change)."""
from __future__ import annotations

from api.service import blank_input_groups
from common.config import BLANK_INPUTS_NOTICE
from common.schemas import PatientInput
from models.conformal_masked import GROUP_NAMES
from tests.test_api import make

COMPLETE = {
    "age": 58, "sex": "male", "bmi": 31, "sbp": 148, "dbp": 92, "fasting_glucose": 105, "hba1c": 6.6, "total_cholesterol": 200,
    "hdl": 45, "ldl": 120, "triglycerides": 150, "smoker": True, "race_ethnicity": 3, "education": 4, "income_ratio": 2.0,
    "vigorous_activity": False, "family_history_heart_attack": False, "family_history_diabetes": True, "pulse": 70,
    "creatinine": 0.9, "uric_acid": 5.5, "alt": 25, "ast": 22, "ggt": 30, "albumin": 4.2, "bun": 14, "wbc": 6.5,
    "hemoglobin": 14.5, "platelets": 250, "rdw": 13.0, "urine_acr": 10,
}


def test_only_the_required_inputs_leaves_every_group_blank():
    assert blank_input_groups(PatientInput(age=50, sex="female", bmi=27)) == GROUP_NAMES


def test_a_complete_record_has_no_blank_group():
    assert blank_input_groups(PatientInput(**COMPLETE)) == []


def test_a_group_counts_as_blank_only_when_all_its_inputs_are_missing():
    partly = {k: v for k, v in COMPLETE.items() if k not in ("wbc", "hemoglobin", "platelets")}          # rdw still given
    assert blank_input_groups(PatientInput(**partly)) == []
    whole = {k: v for k, v in COMPLETE.items() if k not in ("wbc", "hemoglobin", "platelets", "rdw")}
    assert blank_input_groups(PatientInput(**whole)) == ["blood count"]


def test_the_api_returns_the_groups_and_the_caution_only_for_incomplete_records():
    client = make()
    a = client.post("/assessments", json={"input": COMPLETE, "mode": "strict"}).json()
    assert a["blank_input_groups"] == [] and a["completeness_note"] is None
    b = client.post("/assessments", json={"input": {"age": 58, "sex": "male", "bmi": 31}, "mode": "strict"}).json()
    assert b["blank_input_groups"] == GROUP_NAMES and b["completeness_note"] == BLANK_INPUTS_NOTICE
    assert "complete records only" in b["completeness_note"]


def test_the_pregnancy_notice_appears_only_when_the_record_says_pregnant():
    from common.config import PREGNANCY_NOTICE
    client = make()
    base = {"age": 30, "sex": "female", "bmi": 24}
    assert client.post("/assessments", json={"input": base, "mode": "strict"}).json()["pregnancy_note"] is None
    no = client.post("/assessments", json={"input": {**base, "pregnant": False}, "mode": "strict"}).json()
    assert no["pregnancy_note"] is None
    yes = client.post("/assessments", json={"input": {**base, "pregnant": True}, "mode": "strict"}).json()
    assert yes["pregnancy_note"] == PREGNANCY_NOTICE and "Not validated in pregnancy" in yes["pregnancy_note"]


def test_the_mock_api_mirrors_the_pregnancy_notice_word_for_word():
    from pathlib import Path

    from common.config import PREGNANCY_NOTICE
    assert f"'{PREGNANCY_NOTICE}'" in Path("frontend/src/api/mock.ts").read_text(encoding="utf-8")
