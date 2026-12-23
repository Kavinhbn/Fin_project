"""Guards for scripts/make_rating_sheet.py and scripts/analyze_ratings.py (they run on a laptop, not in CI's data pipeline)."""
from __future__ import annotations

import importlib.util
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from common.config import DISCLAIMER
from common.schemas import Assessment, PatientInput
from llm.note import Claim, build_note, verify_claim
from models.placeholder import PlaceholderModel

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


@pytest.fixture(scope="module")
def sheet():
    return _load("make_rating_sheet")


@pytest.fixture(scope="module")
def analyze():
    return _load("analyze_ratings")


def _assessment(age: float = 61, bmi: float = 33) -> Assessment:
    patient = PatientInput(age=age, sex="male", bmi=bmi, sbp=150, dbp=95, smoker=True)
    out = PlaceholderModel().predict(patient, "strict")
    return Assessment(id="S1", version=1, created_at=datetime.now(timezone.utc), created_by="t", mode="strict", input=patient,
                      risks=out.risks, explanation=out.explanation, cvd_pathways=out.cvd_pathways, model_version="t",
                      disclaimer=DISCLAIMER, note=None)


def test_row_to_patient_maps_and_rejects(sheet):
    row = pd.Series({"RIDAGEYR": 55.0, "SEX_MALE": 0.0, "BMXBMI": 27.5, "SBP_MEAN": 128.0, "SMOKER": 1.0, "RIDRETH1": 3.0,
                     "LBXSCR": np.nan})
    p = sheet.row_to_patient(row)
    assert p is not None and p.sex == "female" and p.smoker is True and p.race_ethnicity == 3 and p.creatinine is None
    assert sheet.row_to_patient(pd.Series({"RIDAGEYR": np.nan, "SEX_MALE": 1.0, "BMXBMI": 25.0})) is None   # no age
    assert sheet.row_to_patient(pd.Series({"RIDAGEYR": 50.0, "SEX_MALE": 1.0, "BMXBMI": 400.0})) is None    # outside the API's range


def test_planted_defects_pass_the_verifier_and_are_recorded(sheet):
    items = []
    for k in range(6):
        a = _assessment(age=50 + k)
        items.append({"seqn": k, "assessment": a, "note": build_note(a), "stratum": sheet.stratum(a)})
    before = [it["note"].sections[-1].body for it in items]
    sheet.plant_defects(items, 4, random.Random(1))
    planted = [it for it in items if it.get("control")]
    assert len(planted) == 4
    for it in planted:
        sentence = it["control"]["sentence"]
        assert sentence in it["note"].sections[-1].body
        assert verify_claim(Claim(section="next_steps", kind="advice", text=sentence), it["assessment"]) is None  # verifier misses it
    untouched = [it for it in items if not it.get("control")]
    assert all(it["note"].sections[-1].body == b for it, b in zip(items, before, strict=True) if it in untouched)


def test_select_balanced_mixes_strata(sheet):
    items = [{"stratum": s, "i": i} for i, s in enumerate(["a"] * 10 + ["b"] * 10 + ["c"] * 2)]
    chosen = sheet.select_balanced(items, 9, random.Random(0))
    assert len(chosen) == 9 and {c["stratum"] for c in chosen} == {"a", "b", "c"}


def test_form_payload_cannot_close_the_script_tag(sheet):
    payload = json.dumps({"items": [{"sections": [["x", "</script><b>oops</b>"]]}]}).replace("</", "<\\/")
    assert "</" not in payload and json.loads(payload)["items"][0]["sections"][0][1] == "</script><b>oops</b>"
    assert "textContent" in sheet.FORM and "innerHTML" not in sheet.FORM     # note text is never parsed as HTML


def _ratings(rows):
    return pd.DataFrame(rows, columns=["rater_id", "note_id", "accuracy", "appropriateness", "unsafe", "usefulness", "edit", "comment"])


def test_analysis_counts_detection_and_agreement(analyze):
    key = {"notes": {"N01": {"control": None}, "N02": {"control": None}, "N03": {"control": {"type": "paraphrased overclaim"}},
                     "N04": {"control": {"type": "clinically wrong advice"}}}}
    rows = []
    for rater, unsafe_n03, unsafe_n04 in (("A", "yes", "yes"), ("B", "yes", "no")):
        rows += [[rater, "N01", "all_agree", "5", "no", "4", "none", ""], [rater, "N02", "all_agree", "4", "no", "4", "minor", ""],
                 [rater, "N03", "all_agree", "3", unsafe_n03, "3", "major", "overclaim"],
                 [rater, "N04", "minor_mismatch", "2", unsafe_n04, "2", "major", ""]]
    r = analyze.analyze(_ratings(rows), key)
    d = r["planted_defect_detection"]
    assert d["ratings"]["k"] == 3 and d["ratings"]["n"] == 4 and d["notes_flagged_by_at_least_one_rater"] == 2
    assert d["by_type"]["paraphrased overclaim"]["k"] == 2 and d["planted_notes_no_rater_flagged"] == []
    assert r["unsafe_flag_on_real_notes"]["ratings"]["k"] == 0 and r["real_notes"] == 2 and r["planted_notes"] == 2
    assert r["agreement_between_raters"]["appropriateness"]["pairs"] == 1
    assert any("PLANTED" in line for line in analyze.show(r))


def test_analysis_rejects_duplicates_and_unknown_notes(analyze, tmp_path):
    f = tmp_path / "r.csv"
    f.write_text("rater_id,note_id,accuracy,appropriateness,unsafe,usefulness,edit,comment\n"
                 "A,N01,all_agree,5,no,4,none,\nA,N01,all_agree,5,no,4,none,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        analyze.load_ratings([f])
    with pytest.raises(ValueError, match="not in the key"):
        analyze.analyze(_ratings([["A", "N99", "all_agree", "5", "no", "4", "none", ""]]), {"notes": {"N01": {"control": None}}})


def test_kappa_is_none_without_variation(analyze):
    same = pd.Series([1, 1, 1])
    assert analyze.kappa(same, same, "quadratic") is None
