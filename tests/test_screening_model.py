"""scripts/evaluate_screening_model.py: who counts as knowing they are ill, the share found among the top-scored adults, and the model B training rows."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("evaluate_screening_model_for_test", SCRIPTS / "evaluate_screening_model.py")
        assert spec and spec.loader
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(SCRIPTS))
    return m


def test_knows_uses_doctor_told_and_medicine_answers(mod):
    df = pd.DataFrame({"DIQ010": [1, 2, 2, 2], "DIQ050": [2, 1, 2, 2], "DIQ070": [2, 2, 1, 2],
                       "BPQ020": [1, 2, 2, 2], "BPQ040A": [2, 1, 2, 2]})
    k = mod.knows(df)
    assert k["diabetes"].tolist() == [True, True, True, False]
    assert k["hypertension"].tolist() == [True, True, False, False]


def test_share_found_counts_cases_in_the_top_scored_rows(mod):
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert mod.share_found(y, p, 0.2) == pytest.approx(0.5)        # top 2 rows: one of the two cases
    assert mod.share_found(y, p, 0.3) == pytest.approx(1.0)         # top 3 rows reach the second case
    assert mod.share_found(y, p, 1.0) == pytest.approx(1.0)


def test_model_b_is_fitted_only_on_adults_who_do_not_know_they_are_ill(mod, monkeypatch):
    seen = {}

    class Est:
        def fit(self, X, y):
            seen["n"], seen["y"] = len(X), y.copy()
            return self
    monkeypatch.setattr(mod, "xgb_factory", lambda params: (lambda: Est()))
    monkeypatch.setattr(mod, "select_features", lambda d, m: ["RIDAGEYR"])
    df = pd.DataFrame({"RIDAGEYR": [40, 50, 60, 70], "diabetes": [1, 1, 1, 0], "DIQ010": [1, 2, 2, 2], "DIQ050": [2] * 4, "DIQ070": [2] * 4,
                       "BPQ020": [2] * 4, "BPQ040A": [2] * 4})
    mod.fit_screening_model(df, "diabetes", {})
    assert seen["n"] == 3 and seen["y"].tolist() == [1, 1, 0]       # the adult who knows (row 0) is not a training row


def test_the_script_refuses_to_overwrite_an_existing_report(tmp_path):
    out = tmp_path / "already_there.json"
    out.write_text("{}", encoding="utf-8")
    res = subprocess.run([sys.executable, str(SCRIPTS / "evaluate_screening_model.py"), "--out", str(out)],
                         capture_output=True, text=True, timeout=120, cwd=ROOT, check=False)
    assert res.returncode != 0 and "refusing to overwrite" in (res.stderr + res.stdout)
    assert out.read_text(encoding="utf-8") == "{}"
