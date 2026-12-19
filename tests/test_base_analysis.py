"""Guards for scripts/analyze_base_model.py: the derived inputs, the leave-one-cycle-out design and the adoption rule."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preprocessing import features

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_base_model.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("analyze_base_model", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _frame(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cycles = np.array(["D", "E", "F", "G", "H", "I"])
    age = rng.uniform(20, 80, n)
    risk = (age - 20) / 60 + rng.normal(0, 0.25, n)
    df = pd.DataFrame({
        "CYCLE": cycles[np.arange(n) % 6], "RIDAGEYR": age, "SEX_MALE": rng.integers(0, 2, n).astype(float),
        "BMXBMI": rng.normal(28, 5, n), "LBXTC": rng.normal(190, 30, n), "LBDHDD": rng.normal(52, 12, n),
        "LBXTR": rng.normal(130, 40, n), "LBXSCR": rng.normal(0.9, 0.2, n).clip(0.3), "LBXSASSI": rng.normal(25, 8, n),
        "LBXSATSI": rng.normal(25, 9, n).clip(3), "LBXSBU": rng.normal(14, 4, n),
        "LBXGH": rng.normal(5.6, 0.6, n), "LBXGLU": rng.normal(100, 15, n), "SBP_MEAN": rng.normal(122, 15, n), "DBP_MEAN": rng.normal(74, 9, n),
    })
    for t, cut in (("diabetes", 0.75), ("hypertension", 0.55), ("cvd", 0.85)):
        df[t] = (risk + rng.normal(0, 0.1, n) > cut).astype(float)
    return df


def test_egfr_matches_the_ckd_epi_2021_equation(mod):
    df = pd.DataFrame({"SEX_MALE": [1.0, 0.0, 0.0], "RIDAGEYR": [40.0, 40.0, 70.0], "LBXSCR": [1.0, 0.8, 0.6],
                       "LBXTC": [200.0] * 3, "LBDHDD": [50.0] * 3, "LBXTR": [100.0] * 3, "LBXSASSI": [25.0] * 3,
                       "LBXSATSI": [25.0] * 3, "LBXSBU": [14.0] * 3})
    out = mod.add_derived(df)
    assert out["EGFR"].tolist() == pytest.approx([97.58, 95.46, 96.5], abs=0.05)  # worked by hand from the published equation
    assert out["NON_HDL"].iloc[0] == 150 and out["TC_HDL"].iloc[0] == 4 and out["TG_HDL"].iloc[0] == 2


def test_ratios_do_not_produce_infinities(mod):
    df = _frame(12)
    df.loc[0, "LBDHDD"], df.loc[1, "LBXSATSI"], df.loc[2, "LBXSCR"] = 0.0, 0.0, 0.0
    out = mod.add_derived(df)
    assert not np.isinf(out[mod.DERIVED].to_numpy(dtype=float)).any()
    assert np.isnan(out.loc[0, "TC_HDL"]) and np.isnan(out.loc[1, "AST_ALT"]) and np.isnan(out.loc[2, "BUN_CR"])


def test_derived_inputs_never_touch_a_label_defining_column(mod):
    assert not set(mod.DERIVED) & {c for cols in features.LEAKY.values() for c in cols}
    assert not set(mod.DERIVED) & features.NEVER_FEATURES
    a = _frame(60)
    b = a.copy()
    b[["LBXGH", "LBXGLU", "SBP_MEAN", "DBP_MEAN"]] = 999.0          # changing glucose / blood pressure must not change them
    pd.testing.assert_frame_equal(mod.add_derived(a)[mod.DERIVED], mod.add_derived(b)[mod.DERIVED])


def test_use_inputs_restores_the_global_input_list(mod):
    before = list(features.BASE_FEATURES)
    with pytest.raises(RuntimeError), mod.use_inputs(["RIDAGEYR"]):
        assert features.BASE_FEATURES == ["RIDAGEYR"]
        raise RuntimeError
    assert features.BASE_FEATURES == before


def test_every_row_is_scored_by_a_model_that_never_saw_its_cycle(mod):
    df = _frame()
    params = {t: {"n_estimators": 20, "max_depth": 2} for t in mod.TARGETS}
    inputs = ["RIDAGEYR", "SEX_MALE", "BMXBMI"]
    pred = mod.loco_predict(df, inputs, params)
    assert pred.notna().all().all() and pred.shape == (len(df), 3)
    assert roc_auc(df, pred, "diabetes") > 0.7                       # the toy signal (age) is found
    # a model that cannot see the label of cycle D must give identical predictions for D when D's labels are scrambled
    scrambled = df.copy()
    scrambled.loc[scrambled["CYCLE"] == "D", list(mod.TARGETS)] = 1.0 - scrambled.loc[scrambled["CYCLE"] == "D", list(mod.TARGETS)]
    again = mod.loco_predict(scrambled, inputs, params)
    d = df["CYCLE"] == "D"
    np.testing.assert_allclose(pred.loc[d].to_numpy(), again.loc[d].to_numpy())


def roc_auc(df, pred, t):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(df[t].astype(int), pred[t])


def test_adoption_needs_every_cycle_and_an_interval_above_zero(mod):
    df = _frame(900, seed=3)
    rng = np.random.default_rng(1)
    base = pd.DataFrame(rng.uniform(size=(len(df), 3)), index=df.index, columns=list(mod.TARGETS))
    yv = df[list(mod.TARGETS)].to_numpy(int)
    draws = [rng.integers(0, len(df), len(df)) for _ in range(40)]
    base_boot = mod.boot_aucs(yv, base.to_numpy(), draws)
    same = mod.compare(df, base, base.copy(), draws, base_boot)
    assert same["macro"]["difference"] == 0 and same["macro"]["adopt"] is False
    better = pd.DataFrame(np.clip(yv * 0.5 + rng.uniform(0, 0.5, yv.shape), 0, 1), index=df.index, columns=list(mod.TARGETS))
    win = mod.compare(df, base, better, draws, base_boot)
    assert win["macro"]["cycles_improved"] == 6 and win["macro"]["adopt"] is True
    assert all(h["adopt"] for h in win["per_head"].values())


def test_subgroups_below_the_size_floor_are_skipped_not_scored(mod):
    df = _frame(700)
    df["RIDRETH1"] = np.where(np.arange(len(df)) < 40, 5, 3)         # 40 adults in one group: too few
    df["RIDRETH1"] = df["RIDRETH1"].astype(float)
    pred = pd.DataFrame(np.random.default_rng(2).uniform(size=(len(df), 3)), columns=list(mod.TARGETS))
    rows = mod.subgroup_table(df, pred, boot=5)
    small = next(r for r in rows if r["family"] == "ethnicity" and r["level"] == mod.RACE[5])
    assert "skipped" in small and "diabetes" not in small
