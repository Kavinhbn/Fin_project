"""Guards for scripts/analyze_screening_reliability.py and scripts/analyze_mortality_validation.py (helpers only; no model training)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scr():
    return _load("analyze_screening_reliability")


@pytest.fixture(scope="module")
def mort():
    return _load("analyze_mortality_validation")


def test_wilson_interval_is_sensible(scr):
    lo, hi = scr.wilson(90, 100)
    assert 0.82 < lo < 0.90 < hi < 0.95
    assert np.isnan(scr.wilson(0, 0)[0])
    assert scr.wilson(100, 100)[1] == pytest.approx(1.0)


def test_youden_threshold_separates_two_clear_groups(scr):
    p = np.r_[np.linspace(0.05, 0.3, 50), np.linspace(0.6, 0.95, 50)]
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    assert 0.3 < scr.youden_threshold(p, y) <= 0.6


def test_groups_follow_the_documented_bands(scr):
    df = pd.DataFrame({"SEX_MALE": [0.0, 1.0, np.nan], "RIDAGEYR": [25, 45, 70], "RIDRETH1": [3, 4, 9], "BMXBMI": [22.0, 27.0, np.nan]})
    g = scr.group_labels(df)
    assert g["sex"].tolist()[:2] == ["female", "male"] and pd.isna(g["sex"].iloc[2])
    assert g["age"].tolist() == ["20-39", "40-59", "60+"]
    assert g["BMI"].iloc[:2].tolist() == ["<25", "25-29.9"] and pd.isna(g["BMI"].iloc[2])
    assert g["ethnicity"].iloc[:2].tolist() == ["Non-Hispanic White", "Non-Hispanic Black"] and pd.isna(g["ethnicity"].iloc[2])


def test_undiagnosed_split_uses_what_people_were_told(scr):
    rng = np.random.default_rng(0)
    n = 900
    y = (rng.uniform(size=n) < 0.3).astype(float)
    df = pd.DataFrame({"diabetes": y, "hypertension": y, "DIQ010": np.where(y == 1, rng.choice([1, 2], n), 2),
                       "DIQ050": 2, "DIQ070": 2, "BPQ020": np.where(y == 1, rng.choice([1, 2], n), 2), "BPQ040A": 2})
    P = pd.DataFrame({"diabetes": y * 0.6 + rng.uniform(0, 0.4, n), "hypertension": y * 0.6 + rng.uniform(0, 0.4, n)})
    res = scr.undiagnosed_table(df, P, boot=10)
    d = res["diabetes"]
    told = (df["DIQ010"] == 1) & (y == 1)
    assert d["already diagnosed"]["n_cases"] == int(told.sum())
    assert d["undiagnosed"]["n_cases"] == int(((y == 1) & ~told).sum())
    assert d["undiagnosed"]["auroc_vs_healthy"] > 0.9               # the toy score separates cases from healthy adults


def test_covered_and_uncertain_read_the_set_membership(scr):
    sets = np.array([[True, False], [False, True], [True, True], [False, False]])
    y = np.array([0, 0, 1, 1])
    cov, unc = scr.covered_and_uncertain(sets, y, np.ones(4, bool))
    assert cov.tolist() == [1.0, 0.0, 1.0, 0.0] and unc.tolist() == [0.0, 0.0, 1.0, 0.0]


def test_mortality_record_is_parsed_with_cdc_column_positions(mort):
    # layout of NHANES_2015_2016_MORT_2019_PUBLIC.dat: SEQN 1-6, ELIGSTAT 15, MORTSTAT 16, UCOD 17-19, MCOD flags 20-21, months 43-45 / 46-48
    alive = "83732".ljust(14) + "1" + "0" + "   " + ".." + " " * 21 + " 43" + " 42"
    dead = "83733".ljust(14) + "1" + "1" + "001" + "01" + " " * 21 + "100" + " 99"
    df = mort.parse_mortality(alive + "\r\n" + dead + "\r\n")
    assert df["SEQN"].tolist() == [83732, 83733] and df["ELIGSTAT"].tolist() == [1, 1] and df["MORTSTAT"].tolist() == [0, 1]
    assert df["UCOD_LEADING"].tolist() == ["", "001"] and df["PERMTH_EXM"].tolist() == [42, 99] and df["PERMTH_INT"].tolist() == [43, 100]


def test_cohort_counts_cvd_deaths_only_for_heart_or_stroke(mort):
    df = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5]})
    m = pd.DataFrame({"SEQN": [1, 2, 3, 4, 5], "ELIGSTAT": [1, 1, 1, 1, 3], "MORTSTAT": [0, 1, 1, 1, 0],
                      "UCOD_LEADING": ["", "001", "002", "005", ""], "PERMTH_EXM": [50, 30, 20, 10, 40]})
    c = mort.build_cohort(df, m)
    assert c["SEQN"].tolist() == [1, 2, 3, 4]                         # the ineligible participant is dropped
    assert c["E_ALL"].tolist() == [0, 1, 1, 1] and c["E_CVD"].tolist() == [0, 1, 0, 1]   # cancer death is not a CVD death


def test_gradient_reports_a_rate_ratio_when_risk_marks_the_deaths(mort):
    rng = np.random.default_rng(1)
    n = 3000
    age = rng.uniform(20, 79, n)
    score = rng.normal(size=n)
    t = np.full(n, 120.0)
    e = (rng.uniform(size=n) < 1 / (1 + np.exp(-(score * 1.5 - 2)))).astype(int)   # deaths follow the score
    g = mort.gradient(age, score, t, e)
    assert g["top third"]["rate_per_1000_py"] > 2 * g["bottom third"]["rate_per_1000_py"]
    assert g["rate_ratio_top_vs_bottom"]["ci95"][0] > 1


def test_cox_c_index_finds_a_real_signal_and_is_chance_for_noise(mort):
    pytest.importorskip("lifelines")
    rng = np.random.default_rng(2)
    n = 1500
    x = rng.normal(size=n)
    t = rng.exponential(scale=np.exp(-x)) * 10 + 0.1
    e = (rng.uniform(size=n) < 0.7).astype(int)
    real = mort.cv_cox_scores(pd.DataFrame({"x": x}), t, e)
    noise = mort.cv_cox_scores(pd.DataFrame({"x": rng.normal(size=n)}), t, e)
    assert mort.c_index(t, e, real) > 0.65 and 0.45 < mort.c_index(t, e, noise) < 0.56


def test_safe_union_never_covers_less_or_abstains_less_than_either_rule(scr):
    rng = np.random.default_rng(3)
    n = 1500
    df = pd.DataFrame({"SEX_MALE": rng.integers(0, 2, n).astype(float), "RIDAGEYR": rng.uniform(20, 80, n),
                       "RIDRETH1": rng.integers(1, 6, n).astype(float), "BMXBMI": rng.normal(28, 5, n).clip(15, 60),
                       "diabetes": rng.integers(0, 2, n), "hypertension": rng.integers(0, 2, n), "cvd": rng.integers(0, 2, n)})
    run = {"reweighted": {}, "mondrian": {"age": {}}}
    for t in scr.TARGETS:
        run["reweighted"][t] = rng.uniform(size=(n, 2)) < 0.6
        age = (rng.uniform(size=(n, 2)) < 0.6).astype(np.int8)
        age[rng.uniform(size=n) < 0.2] = -1                                   # rows where the age band could not be calibrated
        run["mondrian"]["age"][t] = age
    table = scr.age_calibration_table(df, run)
    assert "all adults" in table and any(k.startswith("age:") for k in table)
    for row in table.values():
        for t in scr.TARGETS:
            ship, band, union = (row[t][m] for m in ("shipped (re-weighted)", "age-band calibration", "safe union"))
            assert union["coverage"] >= max(ship["coverage"], band["coverage"]) - 1e-12
            assert union["uncertain"] >= max(ship["uncertain"], band["uncertain"]) - 1e-12


def test_older_only_rule_changes_nothing_under_60_and_equals_the_age_band_set_from_60(scr):
    rng = np.random.default_rng(5)
    n = 2000
    df = pd.DataFrame({"SEX_MALE": rng.integers(0, 2, n).astype(float), "RIDAGEYR": rng.uniform(20, 80, n),
                       "RIDRETH1": rng.integers(1, 6, n).astype(float), "BMXBMI": rng.normal(28, 5, n).clip(15, 60),
                       "diabetes": rng.integers(0, 2, n), "hypertension": rng.integers(0, 2, n), "cvd": rng.integers(0, 2, n)})
    run = {"reweighted": {}, "mondrian": {"age": {}}}
    for t in scr.TARGETS:
        run["reweighted"][t] = rng.uniform(size=(n, 2)) < 0.6
        age = (rng.uniform(size=(n, 2)) < 0.4).astype(np.int8)
        age[rng.uniform(size=n) < 0.2] = -1
        run["mondrian"]["age"][t] = age
    table = scr.age_calibration_table(df, run)
    for t in scr.TARGETS:
        for group in ("age: 20-39", "age: 40-59"):
            assert table[group][t][scr.OLDER_ONLY] == table[group][t][scr.SHIPPED]
        assert table["age: 60+"][t][scr.OLDER_ONLY] == table["age: 60+"][t][scr.BANDED]
    assert set(scr.older_only_decision(table)) == set(scr.TARGETS)


def test_older_only_decision_applies_each_criterion(scr):
    def cell(coverage: float, uncertain: float) -> dict[str, float]:
        return {"coverage": coverage, "uncertain": uncertain}

    def table(older: tuple[float, float], everyone: tuple[float, float], other_group_rule: float) -> dict:
        shipped_older, shipped_all, shipped_other = cell(0.83, 0.40), cell(0.91, 0.30), cell(0.92, 0.30)
        return {"all adults": {t: {scr.SHIPPED: shipped_all, scr.OLDER_ONLY: cell(0.92, everyone[1])} for t in scr.TARGETS},
                "age: 60+": {t: {scr.SHIPPED: shipped_older, scr.OLDER_ONLY: cell(older[0], older[1])} for t in scr.TARGETS},
                "BMI: 30+": {t: {scr.SHIPPED: shipped_other, scr.OLDER_ONLY: cell(other_group_rule, 0.3)} for t in scr.TARGETS}}

    ok = scr.older_only_decision(table((0.91, 0.41), (0.92, 0.32), 0.93))["diabetes"]
    assert ok["adopt"] and all(ok["checks"].values())
    short = scr.older_only_decision(table((0.89, 0.41), (0.92, 0.32), 0.93))["diabetes"]
    assert not short["adopt"] and not short["checks"][f"adults {scr.OLDER_AGE}+ reach 90% coverage"]
    costly = scr.older_only_decision(table((0.91, 0.70), (0.92, 0.45), 0.93))["diabetes"]
    assert not costly["adopt"] and costly["extra_uncertain_all_adults"] == pytest.approx(0.15)
    worse = scr.older_only_decision(table((0.91, 0.41), (0.92, 0.32), 0.90))["diabetes"]
    assert not worse["adopt"] and worse["worst_group"] == "BMI: 30+"


def test_boosted_cox_finds_a_signal_and_each_risk_alone_gets_its_own_hazard_ratio(mort):
    pytest.importorskip("lifelines")
    rng = np.random.default_rng(4)
    n = 1200
    x = rng.normal(size=n)
    t = rng.exponential(scale=np.exp(-x)) * 10 + 0.1
    e = (rng.uniform(size=n) < 0.7).astype(int)
    score = mort.cv_boosted_cox_scores(pd.DataFrame({"x": x, "noise": rng.normal(size=n)}), t, e)
    assert mort.c_index(t, e, score) > 0.62
    base = pd.DataFrame({"age": rng.uniform(20, 80, n), "age2": rng.uniform(0, 1, n), "male": rng.integers(0, 2, n).astype(float)})
    risks = pd.DataFrame({"risk_diabetes": x + rng.normal(0, 0.3, n), "risk_hypertension": x + rng.normal(0, 0.3, n),
                          "risk_cvd": rng.normal(size=n)})
    hr = mort.hazard_ratios_alone(base, risks, t, e)
    assert set(hr) == {"risk_diabetes", "risk_hypertension", "risk_cvd"}
    assert hr["risk_diabetes"]["hazard_ratio"] > 1.2 and hr["risk_hypertension"]["hazard_ratio"] > 1.2
    assert hr["risk_cvd"]["ci95"][0] < 1.0 < hr["risk_cvd"]["ci95"][1]       # an uninformative risk is not significant


def test_gradient_accepts_finer_age_bands(mort):
    rng = np.random.default_rng(5)
    n = 4000
    age = rng.uniform(20, 79, n)
    score = rng.normal(size=n)
    t = np.full(n, 100.0)
    e = (rng.uniform(size=n) < 1 / (1 + np.exp(-(score - 2)))).astype(int)
    g10 = mort.gradient(age, score, t, e)
    g5 = mort.gradient(age, score, t, e, mort.AGE_BANDS_5Y)
    assert g5["top third"]["adults"] + g5["middle third"]["adults"] + g5["bottom third"]["adults"] <= n
    assert g5["rate_ratio_top_vs_bottom"]["value"] > 1 and g10["rate_ratio_top_vs_bottom"]["value"] > 1
