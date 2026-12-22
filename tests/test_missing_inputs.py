"""Guards for scripts/evaluate_missing_inputs.py: the removal steps cover every input exactly once, and the pre-set statements are computed as written."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preprocessing.features import BASE_FEATURES, BP_FEATURES, GLUCOSE_FEATURES

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("evaluate_missing_inputs_for_test", SCRIPTS / "evaluate_missing_inputs.py")
        assert spec and spec.loader
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(SCRIPTS))
    return m


def test_steps_remove_every_input_except_age_sex_bmi_exactly_once(mod):
    removed = [c for _, _, cols in mod.STEPS for c in cols]
    assert len(removed) == len(set(removed)), "an input is removed twice"
    everything = set(BASE_FEATURES) | set(GLUCOSE_FEATURES) | set(BP_FEATURES)
    assert set(removed) == everything - {"RIDAGEYR", "SEX_MALE", "BMXBMI"}


def test_steps_are_numbered_in_order_and_start_with_nothing_removed(mod):
    assert [s[0] for s in mod.STEPS] == [f"S{i}" for i in range(8)]
    assert mod.STEPS[0][2] == []


def test_mask_sets_only_the_named_columns_to_missing_and_keeps_the_original(mod):
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    out = mod.mask(df, ["a", "not_there"])
    assert out["a"].isna().all() and out["b"].tolist() == [3.0, 4.0]
    assert df["a"].tolist() == [1.0, 2.0]


def _scen(i, macro, unc, cov=0.9):
    per = {t: {"uncertain_rate": u, "coverage": cov} for t, u in zip(("diabetes", "hypertension", "cvd"), unc, strict=True)}
    return {"id": f"S{i}", "macro_auroc": macro, "per_label": per}


def test_statements_flag_a_scenario_below_the_floor_a_rise_and_a_fall_in_uncertainty(mod):
    res = {"scenarios": [_scen(0, 0.86, (0.3, 0.4, 0.3)), _scen(1, 0.85, (0.35, 0.4, 0.3)), _scen(2, 0.80, (0.30, 0.45, 0.3))]}
    s = mod.statements(res, floor=0.81)
    assert s["1_floor"]["scenarios_below_floor"] == ["S2"] and not s["1_floor"]["holds"]
    assert s["2_order"]["holds"]                                  # accuracy only falls
    assert not s["3_abstention_reacts"]["holds"]                  # diabetes uncertain share fell 5 points from S1 to S2
    assert s["3_abstention_reacts"]["falls"]["diabetes"][0]["from"] == "S1"


def test_statements_accept_a_clean_run_and_flag_an_accuracy_rise(mod):
    clean = {"scenarios": [_scen(0, 0.86, (0.3, 0.4, 0.3)), _scen(1, 0.85, (0.31, 0.41, 0.3)), _scen(2, 0.84, (0.32, 0.42, 0.31))]}
    assert all(v.get("holds", True) for v in mod.statements(clean, floor=0.79).values())
    rising = {"scenarios": [_scen(0, 0.84, (0.3, 0.4, 0.3)), _scen(1, 0.85, (0.3, 0.4, 0.3))]}
    assert not mod.statements(rising, floor=0.79)["2_order"]["holds"]


def test_coverage_is_reported_not_judged(mod):
    res = {"scenarios": [_scen(0, 0.86, (0.3, 0.4, 0.3), cov=0.92), _scen(1, 0.85, (0.3, 0.4, 0.3), cov=0.85)]}
    s = mod.statements(res, floor=0.79)["4_coverage_reported_only"]
    assert list(s["scenarios_with_coverage_below_0.90"]) == ["S1"] and "holds" not in s


def test_floor_reads_the_age_sex_bmi_macro_from_the_complete_colab_run(mod):
    assert np.isclose(mod.reference_floor(), 0.789, atol=0.001)


# --- the paper tables must come only from a complete, full (not --quick) run -------------------------------------------------------------
@pytest.fixture(scope="module")
def assets():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("make_paper_assets_for_missing_test", SCRIPTS / "make_paper_assets.py")
        assert spec and spec.loader
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(SCRIPTS))
    return m


def _run_file(n_scenarios: int, quick: bool) -> dict:
    return {"quick_mode": quick, "bootstrap_resamples": 1000, "n": 5525,
            "results": {"scenarios": [{"id": f"S{i}"} for i in range(n_scenarios)]}}


def _load(assets, monkeypatch, tmp_path, data):
    import json
    (tmp_path / "missing_inputs_20261222_000000.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(assets, "R", tmp_path)
    return assets.missing_run()


def test_complete_full_run_is_accepted_by_the_paper_assets(assets, monkeypatch, tmp_path):
    assert _load(assets, monkeypatch, tmp_path, _run_file(8, False))["n"] == 5525


def test_quick_run_is_refused_by_the_paper_assets(assets, monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError):
        _load(assets, monkeypatch, tmp_path, _run_file(8, True))


def test_run_with_missing_scenarios_is_refused_by_the_paper_assets(assets, monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError):
        _load(assets, monkeypatch, tmp_path, _run_file(5, False))


def test_the_script_refuses_to_overwrite_an_existing_report(tmp_path):
    out = tmp_path / "already_there.json"
    out.write_text("{}", encoding="utf-8")
    import subprocess
    res = subprocess.run([sys.executable, str(SCRIPTS / "evaluate_missing_inputs.py"), "--out", str(out)],
                         capture_output=True, text=True, timeout=120, cwd=ROOT, check=False)
    assert res.returncode != 0 and "refusing to overwrite" in (res.stderr + res.stdout)
    assert out.read_text(encoding="utf-8") == "{}"
