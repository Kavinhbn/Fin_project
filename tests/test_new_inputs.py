"""Guards for scripts/analyze_new_inputs.py (recoding, leakage guard and the adoption rule; no model training)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def ni():
    spec = importlib.util.spec_from_file_location("analyze_new_inputs", SCRIPTS / "analyze_new_inputs.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _raw(ni, rows: list[dict[str, float]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for col in ni.RAW_NEEDED:
        if col not in frame:
            frame[col] = np.nan
    return frame


def test_candidates_are_not_label_defining_and_not_already_inputs(ni):
    ni.check_no_label_defining_columns()  # raises if one is


def test_every_group_column_is_produced_by_the_recoding(ni):
    out = ni.derive_candidates(_raw(ni, [{"SEQN": 1.0}]))
    assert set(ni.CANDIDATE_COLUMNS) <= set(out.columns)


def test_sleep_uses_the_new_question_when_the_old_one_is_absent_and_drops_refusal_codes(ni):
    out = ni.derive_candidates(_raw(ni, [{"SLD010H": 7.0}, {"SLD012": 8.5}, {"SLD010H": 77.0}, {"SLD010H": 99.0}, {}]))
    assert out["SLEEP_HOURS"].iloc[:2].tolist() == [7.0, 8.5]
    assert out["SLEEP_HOURS"].iloc[2:].isna().all()


def test_crp_is_put_on_one_scale_mg_per_litre(ni):
    out = ni.derive_candidates(_raw(ni, [{"LBXCRP": 0.5}, {"LBXHSCRP": 3.2}, {}]))
    assert out["CRP_MG_L"].iloc[0] == pytest.approx(5.0)
    assert out["CRP_MG_L"].iloc[1] == pytest.approx(3.2)
    assert np.isnan(out["CRP_MG_L"].iloc[2])


def test_phq9_needs_all_nine_answers_and_valid_codes(ni):
    full = {item: 1.0 for item in ni.DPQ_ITEMS}
    out = ni.derive_candidates(_raw(ni, [full, {**full, "DPQ050": np.nan}, {**full, "DPQ090": 9.0}]))
    assert out["PHQ9"].iloc[0] == 9.0
    assert out["PHQ9"].iloc[1:].isna().all()


def test_diet_is_kept_only_for_a_reliable_recall(ni):
    out = ni.derive_candidates(_raw(ni, [{"DR1DRSTZ": 1.0, "DR1TSODI": 3000.0}, {"DR1DRSTZ": 2.0, "DR1TSODI": 3000.0}]))
    assert out["DIET_SODIUM"].iloc[0] == 3000.0 and np.isnan(out["DIET_SODIUM"].iloc[1])


def test_yes_no_answers_and_codes_for_refused(ni):
    out = ni.derive_candidates(_raw(ni, [{"PAQ650": 1.0, "PAD680": 300.0, "HUQ010": 2.0}, {"PAQ650": 2.0, "PAD680": 9999.0, "HUQ010": 9.0},
                                         {"PAQ650": 7.0}]))
    assert out["VIGOROUS_REC"].tolist()[:2] == [1.0, 0.0] and np.isnan(out["VIGOROUS_REC"].iloc[2])
    assert out["SEDENTARY_MIN"].iloc[0] == 300.0 and np.isnan(out["SEDENTARY_MIN"].iloc[1])
    assert out["GENERAL_HEALTH"].iloc[0] == 2.0 and np.isnan(out["GENERAL_HEALTH"].iloc[1])


def test_a_dropped_connection_in_the_middle_of_a_file_is_retried(ni, monkeypatch, tmp_path):
    import http.client

    calls = []

    def flaky(items, dest):
        calls.append(len(items))
        if len(calls) < 3:
            raise http.client.IncompleteRead(b"partial", 100)

    monkeypatch.setattr(ni, "ensure_files", flaky)
    monkeypatch.setattr(ni.time, "sleep", lambda _s: None)
    ni.download_with_retries([("DR1TOT", "D", 2005)], tmp_path)
    assert len(calls) == 3
    monkeypatch.setattr(ni, "ensure_files", lambda items, dest: (_ for _ in ()).throw(http.client.IncompleteRead(b"", 1)))
    with pytest.raises(SystemExit):
        ni.download_with_retries([("DR1TOT", "D", 2005)], tmp_path, rounds=2)


def test_eligibility_needs_half_of_adults_recorded(ni):
    share = dict.fromkeys(ni.TRAIN, 0.9) | {"G": 0.0, "H": 0.49}
    assert ni.eligible_cycles(share) == ["D", "E", "F", "I"]


def _result(gain_by_cycle: dict[str, float], diff: float, lo: float) -> dict:
    return {"per_cycle_gain": {c: [g, g, g] for c, g in gain_by_cycle.items()}, "macro": {"difference": diff, "ci95": [lo, diff + 0.002]}}


def test_adoption_rule_applies_each_condition(ni):
    cycles = list(ni.TRAIN)
    good = ni.decide(_result(dict.fromkeys(cycles, 0.004), 0.004, 0.002), cycles)
    assert good["adopt"]
    one_cycle_worse = ni.decide(_result(dict.fromkeys(cycles, 0.004) | {"E": -0.001}, 0.004, 0.002), cycles)
    assert not one_cycle_worse["adopt"] and one_cycle_worse["cycles_better"] == [c for c in cycles if c != "E"]
    interval_touches_zero = ni.decide(_result(dict.fromkeys(cycles, 0.004), 0.004, -0.0001), cycles)
    assert not interval_touches_zero["adopt"]
    too_small = ni.decide(_result(dict.fromkeys(cycles, 0.001), 0.001, 0.0002), cycles)
    assert not too_small["adopt"]
    # a cycle where the input is not recorded may not count against it, but fewer than four recorded cycles cannot qualify
    gain = dict.fromkeys(cycles, 0.004) | {"G": -0.002, "H": -0.002}
    assert ni.decide(_result(gain, 0.004, 0.002), ["D", "E", "F", "I"])["adopt"]
    assert not ni.decide(_result(gain, 0.004, 0.002), ["D", "E", "F"])["adopt"]
    assert not ni.decide(_result(gain, 0.004, 0.002), [])["adopt"]


def test_awareness_check_shows_a_gain_that_exists_only_for_people_already_diagnosed(ni):
    rng = np.random.default_rng(2)
    n = 6000
    disease = rng.uniform(size=n) < 0.3
    known = disease & (rng.uniform(size=n) < 0.5)  # half of the cases already know
    df = pd.DataFrame({"diabetes": disease.astype(int), "hypertension": disease.astype(int), "cvd": 0,
                       "DIQ010": np.where(known, 1.0, 2.0), "DIQ050": 2.0, "DIQ070": 2.0,
                       "BPQ020": np.where(known, 1.0, 2.0), "BPQ040A": 2.0})
    noise = rng.uniform(size=(n, 3))
    base = pd.DataFrame(noise, columns=list(ni.TARGETS))
    helped = noise.copy()
    helped[known] = 0.5 * known[known, None] + 0.5 * noise[known]  # the input only reveals the people who already know
    cand = pd.DataFrame(helped, columns=list(ni.TARGETS))
    res = ni.gain_by_awareness(df, base, cand, boot=30)
    for t in ("diabetes", "hypertension"):
        assert res[t]["already diagnosed"]["difference"] > 0.2
        assert abs(res[t]["undiagnosed"]["difference"]) < 0.05
        assert res[t]["undiagnosed"]["n_cases"] == int((disease & ~known).sum())


def test_gain_where_present_is_positive_when_the_candidate_carries_signal(ni):
    rng = np.random.default_rng(1)
    n = 3000
    y = rng.integers(0, 2, size=(n, 3))
    df = pd.DataFrame(y, columns=list(ni.TARGETS))
    base = pd.DataFrame(rng.uniform(size=(n, 3)), columns=list(ni.TARGETS))
    cand = pd.DataFrame(np.clip(0.5 * y + 0.5 * rng.uniform(size=(n, 3)), 0, 1), columns=list(ni.TARGETS))
    present = rng.uniform(size=n) < 0.6
    res = ni.gain_where_present(df, base, cand, present, boot=30)
    assert res["n_adults"] == int(present.sum())
    assert res["macro_difference"] > 0.2 and res["macro_ci95"][0] > 0
