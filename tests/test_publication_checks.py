"""Guards for scripts/colab_publication_checks.py: the survey-bootstrap weights and the BRFSS mapping."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "colab_publication_checks.py"


@pytest.fixture(scope="module")
def checks():
    spec = importlib.util.spec_from_file_location("colab_publication_checks", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rao_wu_preserves_total_weight_on_average(checks):
    rng = np.random.default_rng(0)
    w = np.array([10.0, 20, 30, 40, 5, 15, 25, 35])
    strata = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    psu = np.array([1, 1, 2, 2, 1, 1, 2, 2])
    totals = np.array([checks.rao_wu_weights(w, strata, psu, rng).sum() for _ in range(4000)])
    assert totals.mean() == pytest.approx(w.sum(), rel=0.03)
    one = checks.rao_wu_weights(w, strata, psu, np.random.default_rng(1))
    assert (one == 0).sum() >= 4          # with 2 PSUs per stratum, one PSU per stratum is dropped and the other doubled
    assert set(np.unique(one / w)) <= {0.0, 2.0}


def test_rao_wu_leaves_single_psu_strata_alone(checks):
    w = np.array([1.0, 2.0, 3.0])
    out = checks.rao_wu_weights(w, np.array([7, 7, 7]), np.array([1, 1, 1]), np.random.default_rng(0))
    assert out.tolist() == w.tolist()


def test_weighted_ece_zero_when_calibrated(checks):
    y = np.array([0, 0, 1, 1] * 25, dtype=float)
    assert checks.weighted_ece(y, np.full(100, 0.5), np.ones(100)) == pytest.approx(0.0)
    assert checks.weighted_ece(y, np.full(100, 0.9), np.ones(100)) == pytest.approx(0.4)


def test_calibration_slope_near_one_for_calibrated_predictions(checks):
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    slope, intercept = checks.calibration_slope(y, p)
    assert slope == pytest.approx(1.0, abs=0.08) and intercept == pytest.approx(0.0, abs=0.08)


def test_brfss_mapping_and_labels(checks):
    raw = pd.DataFrame({
        "Diabetes_012": [0, 1, 2, 0], "HighBP": [1, 0, 1, 0], "HeartDiseaseorAttack": [0, 0, 1, 0], "Stroke": [0, 1, 0, 0],
        "Age": [1, 5, 13, 9], "Sex": [0, 1, 1, 0], "BMI": [22.0, 31.0, 28.0, 25.0], "Smoker": [0, 1, 1, 0], "Education": [6, 4, 1, 3],
    })
    frame, notes = checks.brfss_frame(raw)
    assert len(frame) == 3                                   # the 18-24 row is dropped
    assert frame["RIDAGEYR"].tolist() == [42, 80, 62]
    assert frame["SEX_MALE"].tolist() == [1.0, 1.0, 0.0]
    assert frame["EDUCATION"].tolist() == [3, 1, 2]          # 4 -> 3, 1 -> 1, 3 -> 2
    assert frame["diabetes"].tolist() == [0.0, 1.0, 0.0]     # prediabetes (1) is NOT diabetes
    assert frame["prediabetes"].tolist() == [True, False, False]
    assert frame["cvd"].tolist() == [1.0, 1.0, 0.0]          # stroke or heart disease/attack (rows 2, 3, 4 after the drop)
    assert any("prediabetes" in n for n in notes)


def test_brfss_raw_codes_for_sex_and_smoker(checks):
    raw = pd.DataFrame({"Age": [5, 6], "Sex": [1, 2], "BMI": [20.0, 30.0], "Smoker": [1, 2], "Education": [5, 6], "HighBP": [0, 1]})
    frame, _ = checks.brfss_frame(raw)
    assert frame["SEX_MALE"].tolist() == [1.0, 0.0] and frame["SMOKER"].tolist() == [1.0, 0.0]


def test_brfss_missing_columns_raise(checks):
    with pytest.raises(ValueError, match="not found"):
        checks.brfss_frame(pd.DataFrame({"Age": [5], "Sex": [1]}))


def test_missing_label_columns_are_reported_not_silently_dropped(checks):
    raw = pd.DataFrame({"Age": [5, 6], "Sex": [1, 0], "BMI": [20.0, 30.0], "Smoker": [1, 0], "Education": [5, 6], "HighBP": [0, 1]})
    frame, notes = checks.brfss_frame(raw)
    assert "hypertension" in frame and "cvd" not in frame and "diabetes" not in frame
    assert any(n.startswith("cvd: NOT evaluated") for n in notes) and any(n.startswith("diabetes: NOT evaluated") for n in notes)
