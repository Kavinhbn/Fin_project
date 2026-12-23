"""Guards for scripts/evaluate_lung_feasibility.py: the label rules and the no-leakage check on its input sets."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def lung():
    sys.path.insert(0, str(SCRIPTS))  # the script does `import _bootstrap`
    try:
        spec = importlib.util.spec_from_file_location("evaluate_lung_feasibility", SCRIPTS / "evaluate_lung_feasibility.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


def _frame(g, k, a):
    return pd.DataFrame({"MCQ160G": g, "MCQ160K": k, "MCQ010": a})


def test_chronic_lung_label_rules(lung):
    # (emphysema, bronchitis) -> label: any yes = 1; both no = 0; a lone 'no' or refused/don't know without a yes = undetermined
    df = _frame(g=[1, 2, 2, 2, 7, np.nan, 1, 2], k=[2, 1, 2, 9, 2, 2, np.nan, np.nan], a=[1, 2, 7, np.nan, 1, 2, 2, 1])
    out = lung.define_outcomes(df)["chronic_lung"].tolist()
    assert out[:3] == [1.0, 1.0, 0.0]
    assert np.isnan(out[3]) and np.isnan(out[4]) and np.isnan(out[5])
    assert out[6] == 1.0            # a yes counts even when the other item is missing
    assert np.isnan(out[7])         # one 'no' and one missing is not enough to call someone negative


def test_asthma_label_rules(lung):
    df = _frame(g=[2] * 4, k=[2] * 4, a=[1, 2, 7, np.nan])
    out = lung.define_outcomes(df)["asthma"].tolist()
    assert out[:2] == [1.0, 0.0] and np.isnan(out[2]) and np.isnan(out[3])


def test_smoking_status_levels(lung):
    df = pd.DataFrame({"SMQ020": [2, 1, 1, 1, np.nan], "SMQ040": [np.nan, 3, 1, 2, np.nan]})
    out = lung.smoking_status(df).tolist()
    assert out[:4] == [0.0, 1.0, 2.0, 2.0] and np.isnan(out[4])


def test_input_sets_never_contain_label_items(lung):
    from data_preprocessing import features
    cols = pd.Index([*features.select_features("cvd", "full"), "SMOKING_STATUS", *lung.LABEL_ITEMS])
    sets = lung.input_sets(cols)
    assert all(not (set(v) & lung.LABEL_ITEMS) for v in sets.values())
    assert len(sets["all current inputs"]) == 31


def test_leakage_guard_fires(lung, monkeypatch):
    from data_preprocessing import features
    monkeypatch.setattr(features, "select_features", lambda *a, **k: ["RIDAGEYR", "MCQ160G"])
    with pytest.raises(AssertionError, match="leakage"):
        lung.input_sets(pd.Index(["RIDAGEYR", "MCQ160G", "SEX_MALE", "SMOKER"]))
