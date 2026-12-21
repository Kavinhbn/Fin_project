"""Tests for scripts/colab_baselines_and_positioning.py: risk scores against published worked examples, helpers, drift guards."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "colab_baselines_and_positioning.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("colab_baselines_and_positioning", SCRIPT)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    sys.modules["colab_baselines_and_positioning"] = m
    spec.loader.exec_module(m)
    return m


def _pce(mod, male, black, **kw):
    args = {"age": 55, "tc": 213, "hdl": 50, "sbp": 120, "treated": 0, "smoker": 0, "diabetes": 0} | kw
    return float(mod.pce_ascvd_10y([args["age"]], [male], [black], [args["tc"]], [args["hdl"]], [args["sbp"]], [args["treated"]],
                                   [args["smoker"]], [args["diabetes"]])[0])


# Worked examples from the unit tests / README of the open-source R package bcjaeger/PooledCohort (Goff 2013 equations),
# a 55-year-old with total cholesterol 213, HDL 50, untreated systolic BP 120, non-smoker, no diabetes.
@pytest.mark.parametrize(("male", "black", "unrounded"), [
    (False, True, 0.02998196), (False, False, 0.02054450), (True, True, 0.06061116), (True, False, 0.05378606),
])
def test_pce_matches_reference_worked_example(mod, male, black, unrounded):
    assert _pce(mod, male, black) == pytest.approx(unrounded, abs=2e-6)


@pytest.mark.parametrize(("kw", "expected_pct"), [      # order: female black, female white, male black, male white
    ({"treated": 1}, (4.6, 2.8, 9.9, 6.3)), ({"smoker": 1}, (5.9, 5.0, 10.3, 10.0)), ({"diabetes": 1}, (7.0, 3.9, 11.2, 10.1)),
])
def test_pce_variants_match_reference_to_one_decimal(mod, kw, expected_pct):
    got = [_pce(mod, male, black, **kw) * 100 for male, black in ((False, True), (False, False), (True, True), (True, False))]
    assert [round(g, 1) for g in got] == list(expected_pct)


def test_pce_extra_reference_case(mod):
    # white male, age 54, total cholesterol 170, HDL 50, systolic BP 157 (untreated), smoker, diabetes -> 20.8% in the reference tests
    assert round(_pce(mod, True, False, age=54, tc=170, hdl=50, sbp=157, smoker=1, diabetes=1) * 100, 1) == 20.8


def test_pce_race_other_uses_white_equation_in_scoring(mod):
    df = pd.DataFrame({"RIDAGEYR": [55.0, 55.0], "SEX_MALE": [1.0, 1.0], "RIDRETH1": [4, 1], "LBXTC": [213.0] * 2, "LBDHDD": [50.0] * 2,
                       "SBP_MEAN": [120.0] * 2, "BPQ040A": [np.nan, np.nan], "DIQ010": [2.0, 2.0], "CURRENT_SMOKER": [0.0, 0.0]})
    s = mod.score_table(df)
    assert s["pce"].iloc[0] == pytest.approx(0.06061116, abs=2e-6)     # non-Hispanic Black -> Black equation
    assert s["pce"].iloc[1] == pytest.approx(0.05378606, abs=2e-6)     # any other group -> White equation
    assert s["black"].tolist() == [True, False]


def test_framingham_matches_an_independent_hand_calculation(mod):
    # male, 55, TC 213, HDL 50, untreated SBP 120, non-smoker, no diabetes. No published worked example was available, so the formula is
    # written out again here from the coefficient list (not copied from the function) and the result must be plausible (about 10%).
    total = (np.log(55) * 3.06117 + np.log(213) * 1.12370 - np.log(50) * 0.93263 + np.log(120) * 1.93303 - 23.9802)
    expected = 1 - 0.88936 ** np.exp(total)
    got = float(mod.framingham_cvd_10y([55], [True], [213], [50], [120], [0], [0], [0])[0])
    assert got == pytest.approx(expected, rel=1e-9)
    assert 0.08 < got < 0.13


def test_scores_rise_with_age_pressure_and_smoking(mod):
    for fn in (lambda **k: _pce(mod, False, False, **k),
               lambda **k: float(mod.framingham_cvd_10y([k.get("age", 55)], [False], [213], [50], [k.get("sbp", 120)], [0],
                                                        [k.get("smoker", 0)], [0])[0])):
        base = fn()
        assert 0 < base < 1
        assert fn(age=65) > base
        assert fn(sbp=150) > base
        assert fn(smoker=1) > base


def test_score_table_excludes_rows_outside_the_defined_range_or_with_gaps(mod):
    df = pd.DataFrame({"RIDAGEYR": [35.0, 55.0, 55.0, 79.0], "SEX_MALE": [0.0] * 4, "RIDRETH1": [3] * 4, "LBXTC": [200.0, 200.0, np.nan, 200.0],
                       "LBDHDD": [50.0] * 4, "SBP_MEAN": [120.0] * 4, "BPQ040A": [1.0, np.nan, 2.0, 1.0], "DIQ010": [2.0, 1.0, 2.0, 3.0],
                       "CURRENT_SMOKER": [0.0, 1.0, 0.0, 0.0]})
    s = mod.score_table(df)
    assert s["pce"].isna().tolist() == [True, False, True, False]            # age 35 outside 40-79; missing cholesterol
    assert s["framingham"].isna().tolist() == [False, False, True, True]     # defined for ages 30-74 only (79 is outside)


def test_current_smoker_coding(mod):
    smq020 = pd.Series([1, 1, 1, 2, 1, np.nan, 1])
    smq040 = pd.Series([1, 2, 3, np.nan, np.nan, np.nan, 7])
    assert mod.current_smoker(smq020, smq040).tolist()[:5] == [1.0, 1.0, 0.0, 0.0, pytest.approx(np.nan, nan_ok=True)]
    out = mod.current_smoker(smq020, smq040)
    assert np.isnan(out.iloc[4]) and np.isnan(out.iloc[5]) and np.isnan(out.iloc[6])


def test_preprocessing_fills_with_training_median_and_flags_gaps(mod):
    train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [1.0, 1.0, 2.0, 2.0]})
    prep = mod._Prep().fit(train)
    assert prep.flags == ["a"]
    z = prep.transform(pd.DataFrame({"a": [np.nan], "b": [1.5]}))
    assert z.shape == (1, 3) and z.dtype == np.float32
    # the gap is filled with the TRAINING median (2.0), then standardised with training statistics, and the flag column is 1 -> positive z
    assert z[0, 0] == pytest.approx((2.0 - prep.mu[0]) / prep.sd[0])
    assert z[0, 2] > 0
    all_missing = pd.DataFrame({"a": [np.nan, np.nan], "b": [1.0, 2.0]})
    assert np.isfinite(mod._Prep().fit(all_missing).transform(all_missing)).all()


def test_paired_difference_and_macro_helpers(mod):
    d = mod.paired_difference(np.array([0.9, 0.8, 0.85, 0.95]), np.array([0.7, 0.8, 0.8, 0.9]), 0.07)
    assert d["difference"] == 0.07 and d["ci95"][0] <= d["ci95"][1] and d["share_resamples_not_better"] == 0.25
    y = np.array([[0, 1], [1, 0], [0, 1], [1, 1], [0, 0], [1, 0]])
    p = y * 0.8 + 0.1
    assert mod.macro_auroc(y, p, np.arange(len(y))) == pytest.approx(1.0)


def test_score_models_marks_the_cascade_as_reference_and_reports_a_paired_interval(mod):
    rng = np.random.default_rng(0)
    Y = pd.DataFrame({t: rng.integers(0, 2, 400) for t in mod.TARGETS})
    good = pd.DataFrame({t: np.clip(Y[t] * 0.5 + rng.random(400) * 0.5, 0, 1) for t in mod.TARGETS})
    noise = pd.DataFrame({t: rng.random(400) for t in mod.TARGETS})
    res = mod.score_models({"xgboost_cascade": good, "mlp": noise}, Y, 40, {})
    assert "cascade_minus_this" not in res["xgboost_cascade"]
    diff = res["mlp"]["cascade_minus_this"]
    assert diff["difference"] > 0.1 and diff["ci95"][0] > 0


def test_positioning_table_has_one_cell_per_paper_and_reads_our_numbers_from_reports(mod):
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))["modes"]
    ours = {"strict": metrics["strict"]["xgboost_cascade"], "full": metrics["full"]["xgboost_cascade"]}
    rows = mod.positioning_rows(ours, 39492, 5525, ["mlp", "tabnet"])
    assert all(len(r) == 5 for r in rows)
    text = " ".join(" ".join(r) for r in rows)
    assert f"{ours['strict']['multilabel']['macro_auroc']:.3f}" in text
    assert "MLP 128-64-32" in text and "TabNet" in text and "TabTransformer" not in rows[12][1]
    md = mod.markdown_table(rows)
    assert md[0].count("|") == md[1].count("|") == md[2].count("|")


def test_local_factories_match_the_repository_ones(mod):
    """The Colab file re-declares the comparison models so it needs no Optuna/Boruta; guard against the two copies drifting apart."""
    pytest.importorskip("optuna")
    from models import train
    for name in ("lr_factory", "rf_factory", "lgbm_factory", "cb_factory"):
        assert repr(getattr(mod, name)()) == repr(getattr(train, name)()), name


def test_optional_libraries_are_not_installed_by_importing_the_module(mod):
    assert mod.INSTALL_STATUS == {}      # pip runs only when the file is executed as a script


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_tabtransformer_wrapper_trains_and_predicts_on_a_tiny_problem(mod):
    pytest.importorskip("tab_transformer_pytorch")
    rng = np.random.default_rng(1)
    n = 300
    X = pd.DataFrame({"RIDAGEYR": rng.integers(20, 80, n).astype(float), "BMXBMI": rng.normal(27, 5, n), "RIDRETH1": rng.integers(1, 6, n),
                      "EDUCATION": np.where(rng.random(n) < 0.05, np.nan, rng.integers(1, 6, n))})
    y = (X["RIDAGEYR"] + rng.normal(0, 10, n) > 55).astype(int)
    m = mod.TabTransformerModel(seed=1, quick=True).fit(X, y)
    p = m.predict_proba(X)
    assert p.shape == (n, 2) and np.allclose(p.sum(axis=1), 1.0) and roc_ok(y, p[:, 1])


def roc_ok(y, p) -> bool:
    from sklearn.metrics import roc_auc_score
    return bool(roc_auc_score(y, p) > 0.6)


def test_neural_wrapper_contract_works_inside_the_repository_cross_validation(mod):
    """Regression test: scikit-learn 1.9 rejected the wrappers in cross_val_predict because they had no `predict`.
    A torch-free stub with the same base class runs the real IndependentModel path (clone, 3-fold calibration, fit, predict_proba)."""
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression

    class Stub(mod._NNBase):
        def _fit_core(self, Z, y, X):
            self.m_ = LogisticRegression(max_iter=200).fit(Z, y)

        def _predict_core(self, Z, X):
            return self.m_.predict_proba(Z)[:, 1]

    assert clone(Stub(seed=3, quick=True)).get_params() == {"seed": 3, "quick": True}
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({"a": rng.normal(size=n), "b": np.where(rng.random(n) < 0.1, np.nan, rng.normal(size=n))})
    Y = pd.DataFrame({t: (X["a"] + rng.normal(0, 1, n) > 0).astype(int) for t in mod.TARGETS})
    before = mod.cascade_mod.N_FOLDS
    with mod.calibration_folds(3):
        assert mod.cascade_mod.N_FOLDS == 3
        model = mod.IndependentModel(lambda: Stub(seed=1), "strict", columns_override={t: ["a", "b"] for t in mod.TARGETS}).fit(X, Y)
    assert mod.cascade_mod.N_FOLDS == before                  # restored
    P = model.predict_proba(X)
    assert list(P.columns) == list(mod.TARGETS) and ((P >= 0) & (P <= 1)).all().all()
    assert roc_ok(Y["diabetes"], P["diabetes"])


def test_script_reads_the_data_folder_it_downloaded_into():
    """Regression test: a fresh Colab run clones the repo into ./Fin_project and downloads there, but build_dataset() defaults to the
    CURRENT folder's data/raw, so it must be given the folder explicitly (found by running the file alone in an empty directory)."""
    text = SCRIPT.read_text(encoding="utf-8")
    assert "nhanes.build_dataset(RAW)" in text and "nhanes.build_dataset()" not in text


