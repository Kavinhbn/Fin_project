"""The extended input set (family history + routine lab panel): leakage guard, loading, API mapping, labels."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from api.main import create_app
from api.settings import Settings
from api.store import InMemoryRepository
from common.config import CLINICAL_RANGES
from common.schemas import PatientInput
from data_preprocessing import nhanes
from data_preprocessing.features import (
    BASE_FEATURES,
    CORE_FEATURES,
    EXTENDED_FEATURES,
    NEVER_FEATURES,
    select_features,
)
from explainability.mediation import FEATURE_LABEL
from models.placeholder import PlaceholderModel
from models.trained import API_BOOL_TO_FEATURE, API_TO_FEATURE, TrainedRiskModel, patient_row

ALL_NEW_FIELDS = {
    "family_history_heart_attack": True, "family_history_diabetes": False, "pulse": 72, "creatinine": 1.0,
    "uric_acid": 5.5, "alt": 24, "ast": 22, "ggt": 30, "albumin": 4.3, "bun": 14, "wbc": 6.5,
    "hemoglobin": 14.2, "platelets": 250, "rdw": 13.1, "urine_acr": 8,
}
BUNDLES = Path("models/artifacts/strict/bundle.joblib").exists() and Path("models/artifacts/full/bundle.joblib").exists()


def test_no_input_is_label_defining():
    assert not set(BASE_FEATURES) & NEVER_FEATURES
    # serum glucose from the chemistry panel would leak the diabetes label: it must not even be loaded
    assert "LBXSGL" not in nhanes.COMPONENTS["BIOPRO"]


def test_extended_inputs_follow_the_strict_rules():
    assert set(BASE_FEATURES) == set(CORE_FEATURES) | set(EXTENDED_FEATURES)
    diabetes, hypertension, cvd = (select_features(t, "strict") for t in ("diabetes", "hypertension", "cvd"))
    assert not {"LBXGLU", "LBXGH"} & set(diabetes)
    assert not {"SBP_MEAN", "DBP_MEAN"} & set(hypertension)
    assert set(EXTENDED_FEATURES) <= set(diabetes) & set(hypertension) & set(cvd)


def test_every_extended_feature_is_loaded_from_a_downloaded_component():
    loaded = {col for cols in nhanes.COMPONENTS.values() for col in cols}
    derived = {"FAM_HEART_ATTACK", "FAM_DIABETES", "ACR"}  # built in recode() from MCQ300A/C and URDACT/URXUMA/URXUCR
    assert set(EXTENDED_FEATURES) - derived <= loaded
    assert {"MCQ300A", "MCQ300C", "URDACT", "URXUMA", "URXUCR"} <= loaded


def test_recode_family_history_and_urine_ratio():
    raw = pd.DataFrame({
        "RIAGENDR": [1, 2, 1], "SMQ020": [1, 2, 1], "PAQ605": [1, 2, 1], "DMDEDUC2": [3, 3, 3],
        "INDFMPIR": [1.0, 2.0, 3.0], "MCQ300A": [1, 2, 9], "MCQ300C": [2, 7, 1],
        "URDACT": [np.nan, 12.5, np.nan], "URXUMA": [30.0, 5.0, 4.0], "URXUCR": [150.0, 40.0, 0.0],
    })
    out = nhanes.recode(raw)
    assert out["FAM_HEART_ATTACK"].tolist()[:2] == [1.0, 0.0] and np.isnan(out["FAM_HEART_ATTACK"].iloc[2])  # 9 = don't know
    assert out["FAM_DIABETES"].iloc[0] == 0.0 and np.isnan(out["FAM_DIABETES"].iloc[1])  # 7 = refused
    assert out["ACR"].iloc[0] == pytest.approx(20.0)  # no published ratio: 100 * 30 / 150
    assert out["ACR"].iloc[1] == 12.5  # the published value wins
    assert np.isnan(out["ACR"].iloc[2])  # zero creatinine must not become infinity


def test_2017_2018_chemistry_is_put_on_the_earlier_instrument_scale():
    raw = pd.DataFrame({
        "CYCLE": ["I", "J"], "RIAGENDR": [1, 1], "SMQ020": [1, 1], "PAQ605": [1, 1], "DMDEDUC2": [3, 3],
        "INDFMPIR": [1.0, 1.0], "MCQ300A": [1, 1], "MCQ300C": [1, 1], "URDACT": [10.0, 10.0], "URXUMA": [1.0, 1.0],
        "URXUCR": [1.0, 1.0], "LBXSCR": [1.0, 1.0], "LBXSAL": [4.0, 4.0], "LBXSASSI": [20.0, 20.0], "LBXSATSI": [20.0, 20.0],
        "LBXSBU": [12.0, 12.0], "LBXSGTSI": [30.0, 30.0], "LBXSUA": [5.0, 5.0], "LBXWBCSI": [6.0, 6.0],
    })
    out = nhanes.recode(raw)
    assert out.loc[0, ["LBXSCR", "LBXSAL", "LBXSASSI", "LBXWBCSI"]].tolist() == [1.0, 4.0, 20.0, 6.0]  # cycle I untouched
    assert out.loc[1, "LBXSCR"] == pytest.approx(1.051 * 1.0 - 0.06945)  # CDC backward equations, cycle J only
    assert out.loc[1, "LBXSAL"] == pytest.approx(1.044 * 4.0 + 0.01128)
    assert out.loc[1, "LBXSASSI"] == pytest.approx(1.018 * 20.0 + 3.762)
    assert out.loc[1, "LBXWBCSI"] == 6.0  # the blood count had no method change
    assert set(nhanes.COBAS_TO_EARLIER) <= {col for cols in nhanes.COMPONENTS.values() for col in cols}


def test_schema_accepts_all_new_fields_and_rejects_impossible_values():
    p = PatientInput(age=60, sex="male", bmi=28, **ALL_NEW_FIELDS)
    assert p.urine_acr == 8 and p.family_history_heart_attack is True
    for field, bad in (("albumin", 9), ("creatinine", 0), ("pulse", 10), ("urine_acr", -1), ("platelets", 5000)):
        with pytest.raises(ValidationError):
            PatientInput(age=60, sex="male", bmi=28, **{field: bad})
    assert all(field in CLINICAL_RANGES for field in ALL_NEW_FIELDS if not isinstance(ALL_NEW_FIELDS[field], bool))


def test_patient_row_maps_every_new_field_and_leaves_the_rest_missing():
    columns = [*BASE_FEATURES, "LBXGH", "LBXGLU", "SBP_MEAN", "DBP_MEAN"]
    row = patient_row(PatientInput(age=60, sex="male", bmi=28, **ALL_NEW_FIELDS), columns).iloc[0]
    assert row["FAM_HEART_ATTACK"] == 1.0 and row["FAM_DIABETES"] == 0.0
    assert row["BPXPLS"] == 72 and row["LBXSCR"] == 1.0 and row["ACR"] == 8 and row["LBXPLTSI"] == 250
    bare = patient_row(PatientInput(age=60, sex="male", bmi=28), columns).iloc[0]
    assert bare[EXTENDED_FEATURES].isna().all()
    assert set(API_TO_FEATURE.values()) | set(API_BOOL_TO_FEATURE.values()) >= set(EXTENDED_FEATURES)


def test_every_model_column_has_a_readable_label():
    assert {*BASE_FEATURES, "LBXGH", "LBXGLU", "SBP_MEAN", "DBP_MEAN"} <= set(FEATURE_LABEL)


def test_api_accepts_the_extended_fields_end_to_end():
    client = TestClient(create_app(settings=Settings(), repo=InMemoryRepository(), model=PlaceholderModel()))
    body = {"input": {"age": 58, "sex": "male", "bmi": 31, **ALL_NEW_FIELDS}, "mode": "strict"}
    r = client.post("/assessments", json=body)
    assert r.status_code == 201
    assert r.json()["input"]["creatinine"] == 1.0 and r.json()["input"]["family_history_diabetes"] is False
    bad = client.post("/assessments", json={"input": {"age": 58, "sex": "male", "bmi": 31, "albumin": 12}, "mode": "strict"})
    assert bad.status_code == 422


@pytest.mark.skipif(not BUNDLES, reason="run `python -m models.train` and `python -m models.package` first")
def test_trained_model_uses_the_extended_inputs():
    model = TrainedRiskModel.load()
    assert model is not None
    for mode in ("strict", "full"):
        cols = set(model.bundles[mode]["background"].columns)
        assert set(EXTENDED_FEATURES) <= cols, f"{mode} bundle was built without the extended inputs; re-run models.package"
    base = PatientInput(age=62, sex="male", bmi=31, total_cholesterol=210, hdl=40)
    full = PatientInput(age=62, sex="male", bmi=31, total_cholesterol=210, hdl=40, **ALL_NEW_FIELDS)
    a, b = model.predict(base, "strict"), model.predict(full, "strict")
    assert any(abs(a.risks[d].probability - b.risks[d].probability) > 1e-6 for d in a.risks)
    shown = {d.feature for dis in b.explanation.values() for d in dis.positive + dis.negative}
    assert all(not name.startswith(("LBX", "BPX", "FAM_")) for name in shown)  # readable labels, never raw column names
