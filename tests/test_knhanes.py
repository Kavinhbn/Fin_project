"""Guards for scripts/evaluate_knhanes.py: harmonisation of KNHANES to the NHANES layout and the protocol's decision rules.
No model is scored on KNHANES here. The real-file test reads the local, git-ignored KNHANES files if present and asserts only aggregate properties."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preprocessing.features import assert_no_leakage

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw_knhanes"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("evaluate_knhanes", SCRIPTS / "evaluate_knhanes.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_rows(**overrides) -> pd.DataFrame:
    """One healthy fasting adult per row; each keyword is a list that sets that raw column (all lists must have the same length)."""
    n = len(next(iter(overrides.values())))
    base = {"age": 50.0, "sex": 1.0, "HE_BMI": 24.0, "HE_sbp": 118.0, "HE_dbp": 76.0, "HE_glu": 92.0, "HE_HbA1c": 5.4, "HE_fst": 12.0,
            "HE_chol": 200.0, "HE_HDL_st2": 50.0, "HE_TG": 100.0, "HE_crea": 0.8, "HE_Uacid": 5.0, "HE_ast": 22.0, "HE_alt": 20.0, "HE_BUN": 14.0,
            "HE_WBC": 6.0, "HE_Bplt": 250.0, "HE_HB": 14.0, "HE_Ualb": 10.0, "HE_Ucrea": 100.0, "BS1_1": 3.0, "DI1_dg": 0.0, "DI1_pt": 8.0,
            "DE1_dg": 0.0, "DE1_pt": 8.0, "DI3_dg": 0.0, "DI5_dg": 0.0, "DI6_dg": 0.0, "wt_itvex": 1000.0, "psu": 1.0, "kstrata": 5.0}
    return pd.DataFrame({k: overrides.get(k, [v] * n) for k, v in base.items()})


def test_reduced_inputs_are_production_inputs_without_label_defining_measurements(mod):
    assert len(mod.REDUCED) == 17 and len(set(mod.REDUCED)) == 17
    assert set(mod.REDUCED) <= set(mod.euc.FULL)
    assert not set(mod.REDUCED) & set(mod.LABEL_DEFINING)
    for t in ("diabetes", "hypertension", "cvd"):
        assert_no_leakage(mod.REDUCED, t)


def test_scoring_reuses_the_frozen_code_with_this_protocols_models(mod):
    saved = dict(mod.euc.MODELS), list(mod.euc.PAIRS), dict(mod.euc.PAIR_MEANING)
    try:
        mod.configure_scoring()
        assert set(mod.euc.MODELS) == {"cascade", "logistic", "random forest", "xgboost independent"}
        assert all(cols == mod.REDUCED for cols, _ in mod.euc.MODELS.values())
        assert ("cascade", "logistic") in mod.euc.PAIRS and set(mod.euc.PAIRS) == set(mod.euc.PAIR_MEANING)
    finally:
        mod.euc.MODELS.clear()
        mod.euc.MODELS.update(saved[0])
        mod.euc.PAIRS[:] = saved[1]
        mod.euc.PAIR_MEANING.clear()
        mod.euc.PAIR_MEANING.update(saved[2])


def test_diabetes_label_follows_the_protocol(mod):
    d = raw_rows(DE1_dg=[1, 0, 0, 0, 0, 9, 0, 0], HE_HbA1c=[5.4, 6.5, 5.4, 5.4, 5.4, 5.4, 5.4, 5.4],
                 HE_glu=[92, 92, 126, 130, 92, 92, 92, 92], HE_fst=[12, 12, 12, 4, 12, 12, 12, 12],
                 DE1_pt=[8, 8, 8, 8, 8, 8, 1, 8])
    out = mod.harmonise(d, "K2021", 0)["diabetes"].tolist()
    # told; HbA1c 6.5; fasting glucose 126; glucose 130 but only 4 h fasting (ignored); nothing positive; code 9 and nothing positive; treated; healthy
    assert out[:5] == [1.0, 1.0, 1.0, 0.0, 0.0] and np.isnan(out[5]) and out[6:] == [1.0, 0.0]


def test_hypertension_and_cvd_labels_follow_the_protocol(mod):
    d = raw_rows(DI1_dg=[1, 0, 0, 0, 0, 0, 0], HE_sbp=[118, 140, 139, 118, 118, 118, 118], HE_dbp=[76, 76, 76, 90, 76, 76, 76],
                 DI1_pt=[8, 8, 8, 8, 1, 8, 8], DI3_dg=[0, 0, 0, 0, 0, 1, 0], DI5_dg=[0, 0, 0, 0, 0, 9, 9], DI6_dg=[0, 0, 0, 0, 0, 0, 0])
    out = mod.harmonise(d, "K2021", 0)
    assert out["hypertension"].tolist() == [1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0]            # told, SBP 140, SBP 139, DBP 90, treated, normal, normal
    cvd = out["cvd"].tolist()
    assert cvd[:5] == [0.0] * 5 and cvd[5] == 1.0 and np.isnan(cvd[6])                      # stroke yes; a 9 with no yes is undetermined, not "no"


def test_ldl_is_friedewald_and_fasting_only(mod):
    d = raw_rows(HE_chol=[200, 200, 200, 200], HE_HDL_st2=[50, 50, 50, 50], HE_TG=[100, 450, 100, 100], HE_fst=[12, 12, 4, 12])
    out = mod.harmonise(d, "K2021", 0)
    assert out["LBDLDL"].iloc[0] == pytest.approx(130.0)
    assert np.isnan(out["LBDLDL"].iloc[1]) and np.isnan(out["LBXTR"].iloc[2]) and np.isnan(out["LBDLDL"].iloc[2])   # TG > 400; not fasting
    assert out["LBXTR"].iloc[3] == 100 and out["LBXTC"].iloc[0] == 200 and out["LBDHDD"].iloc[0] == 50


def test_other_recodes(mod):
    d = raw_rows(sex=[1, 2, 1, 1], BS1_1=[1, 2, 3, 9], HE_Ualb=[10, 10, 10, 10], HE_Ucrea=[100, 50, 0, 100])
    out = mod.harmonise(d, "K2021", 300)
    assert out["SEX_MALE"].tolist() == [1.0, 0.0, 1.0, 1.0]
    assert out["SMOKER"].iloc[:3].tolist() == [0.0, 1.0, 0.0] and np.isnan(out["SMOKER"].iloc[3])
    assert out["ACR"].iloc[0] == pytest.approx(10.0) and out["ACR"].iloc[1] == pytest.approx(20.0) and np.isnan(out["ACR"].iloc[2])
    assert (out["SDMVSTRA"] == 305).all() and (out["CYCLE"] == "K2021").all()


def test_build_knhanes_filters_and_counts_the_flow(mod, monkeypatch):
    def fake_read(raw, year):
        return raw_rows(age=[19.0, 20.0, 60.0, 60.0, 45.0], wt_itvex=[1000.0, 1000.0, np.nan, 1000.0, 1000.0],
                        DE1_dg=[0, 0, 0, 9, 0])
    monkeypatch.setattr(mod, "read_year", fake_read)
    df, flow = mod.build_knhanes(Path("unused"))
    # per year: 5 rows, 4 adults, 3 with a weight, 2 with all three labels (the code-9 diabetes answer with nothing positive is dropped)
    assert flow["K2019"] == {"rows": 5, "adults_20plus": 4, "with_exam_weight": 3, "with_all_three_labels": 2}
    assert len(df) == 8 and set(df["CYCLE"]) == set(mod.YEARS) and df["SDMVSTRA"].nunique() == 4
    assert not df[list(mod.TARGETS)].isna().any().any() and not any(c.startswith("_") for c in df.columns)


def test_schema_problems_flags_missing_column_and_dtype(mod):
    ref = pd.DataFrame({c: [1.0, 2.0] for c in [*mod.REDUCED, *mod.LABEL_DEFINING]})
    knh = raw_rows(age=[30.0, 40.0])
    knh = mod.harmonise(knh, "K2021", 0).drop(columns=["_adult", "_weighted"])
    assert mod.schema_problems(knh, ref) == []
    assert any("missing column ACR" in p for p in mod.schema_problems(knh.drop(columns=["ACR"]), ref))
    assert any("BMXBMI" in p and "dtype" in p for p in mod.schema_problems(knh.astype({"BMXBMI": "float32"}), ref))


def _result(diff_logit, ci_logit, diff_rf, ci_rf, coverage):
    def paired(d, ci):
        return {"difference": d, "ci95": ci}
    return {"paired": {"cascade minus logistic": paired(diff_logit, ci_logit), "cascade minus random forest": paired(diff_rf, ci_rf)},
            "conformal": {"reweighted_to_this_data": {"coverage_per_label": dict(zip(("diabetes", "hypertension", "cvd"), coverage))}}}


def test_decision_rules(mod):
    results = {mod.POOLED: _result(0.02, [0.01, 0.03], 0.01, [-0.001, 0.02], (0.90, 0.89, 0.88))}
    for k in mod.YEARS:
        results[k] = {**_result(0.02, [0, 0], 0.01, [0, 0], (0, 0, 0)), "cycle": k}
    results["K2020"] = {**_result(0.02, [0, 0], -0.002, [0, 0], (0, 0, 0)), "cycle": "K2020"}
    v = mod.verdicts(results)
    assert v["claim 1: cascade vs logistic"]["transfers"] is True
    assert v["claim 1: cascade vs random forest"]["transfers"] is False            # pooled interval includes zero (and one year is negative)
    assert v["claim 2: re-weighted conformal coverage"]["transfers"] is True       # 0.88 is on the line and counts
    results["K2020"] = {**_result(-0.001, [0, 0], 0.01, [0, 0], (0, 0, 0)), "cycle": "K2020"}
    assert mod.verdicts(results)["claim 1: cascade vs logistic"]["transfers"] is False   # one year with the opposite sign breaks the claim
    results[mod.POOLED] = _result(0.02, [0.01, 0.03], 0.01, [0.0, 0.02], (0.90, 0.879, 0.95))
    assert mod.verdicts(results)["claim 2: re-weighted conformal coverage"]["transfers"] is False


@pytest.mark.skipif(not all((RAW / f"hn{yy}_all.sas7bdat").exists() for yy in ("19", "20", "21", "24")), reason="KNHANES files are not on this machine")
def test_real_files_have_plausible_units_and_no_missing_labels(mod):
    df, flow = mod.build_knhanes(RAW)
    assert set(df["CYCLE"]) == set(mod.YEARS) and df["RIDAGEYR"].min() >= 20
    assert not df[list(mod.TARGETS)].isna().any().any() and (df["WTMEC2YR"] > 0).all()
    assert all(f["with_all_three_labels"] > 4000 for f in flow.values())
    for col, (lo, hi) in {"ACR": (2, 30), "LBDLDL": (80, 160), "LBXSCR": (0.6, 1.1), "LBXSUA": (4, 7), "LBXHGB": (12, 16), "LBXPLTSI": (200, 300),
                          "LBXTC": (160, 220), "BMXBMI": (22, 26)}.items():
        assert lo < df[col].median() < hi, col
    assert 0.05 < df["diabetes"].mean() < 0.4 and 0.2 < df["hypertension"].mean() < 0.7 and 0.01 < df["cvd"].mean() < 0.2
    strata = [set(g["SDMVSTRA"]) for _, g in df.groupby("CYCLE")]
    assert sum(len(s) for s in strata) == len(set().union(*strata))                        # no stratum is shared by two years
