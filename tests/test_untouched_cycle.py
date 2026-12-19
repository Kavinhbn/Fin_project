"""Guards for scripts/evaluate_untouched_cycle.py: the cycle-L harmonisation helpers (no model scoring on cycle L)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_untouched_cycle.py"
RAW_L = Path(__file__).resolve().parents[1] / "data" / "raw_2021"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("evaluate_untouched_cycle", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cobas_bridging_only_touches_the_three_analytes_cdc_adjusts(mod):
    df = pd.DataFrame({c: [10.0, 20.0] for c in mod.BIOPRO_COLS})
    out = mod.cobas8000_to_6000(df)
    assert out["LBXSATSI"].tolist() == pytest.approx([1.035 * 10 - 1.529, 1.035 * 20 - 1.529])
    assert out["LBXSGTSI"].tolist() == pytest.approx([0.9444 * 10 + 0.9735, 0.9444 * 20 + 0.9735])
    assert out["LBXSBU"].tolist() == pytest.approx([1.021 * 10 + 0.09386, 1.021 * 20 + 0.09386])
    for untouched in ("LBXSCR", "LBXSUA", "LBXSASSI", "LBXSAL"):      # "Adjustment Not Recommended"
        assert out[untouched].tolist() == [10.0, 20.0]
    assert df["LBXSATSI"].tolist() == [10.0, 20.0]                      # the input frame is not modified


def test_input_sets_are_nested_and_exclude_what_cycle_l_lacks(mod):
    assert len(mod.FULL) == 27 and len(mod.V1) == 24 and len(mod.V2) == 21 and len(mod.ORIGINAL) == 11
    assert not set(mod.NO_LONGER_ASKED) & set(mod.V1) and set(mod.V2) < set(mod.V1) < set(mod.FULL)
    assert {"LBXTR", "LBDLDL", "BPXPLS"} == set(mod.V1) - set(mod.V2)
    assert set(mod.ORIGINAL) <= set(mod.V1)


def test_complete_exam_mask_needs_bmi_glycaemia_and_bp(mod):
    df = pd.DataFrame({"BMXBMI": [25, np.nan, 25, 25, 25], "LBXGH": [5.5, 5.5, np.nan, np.nan, 5.5],
                       "LBXGLU": [np.nan, np.nan, 90, np.nan, np.nan], "SBP_MEAN": [120, 120, 120, 120, np.nan]})
    assert mod.complete_exam(df).tolist() == [True, False, True, False, False]


def test_score_models_pairs_use_the_same_resamples(mod):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (400, 3))
    good = pd.DataFrame(np.clip(y * 0.6 + rng.uniform(0, 0.5, y.shape), 0, 1), columns=list(mod.TARGETS))
    noise = pd.DataFrame(rng.uniform(size=y.shape), columns=list(mod.TARGETS))
    names = {n for pair in mod.PAIRS for n in pair}
    preds = {n: (good if n.startswith("cascade V1") else noise) for n in names}
    draws = [rng.integers(0, 400, 400) for _ in range(30)]
    models, paired = mod.score_models(y, preds, draws)
    assert models["cascade V1"]["macro"]["auroc"] > 0.9 > models["logistic V1"]["macro"]["auroc"] + 0.2
    one = paired["cascade V1 minus logistic V1"]
    assert one["difference"] > 0.3 and one["interval_excludes_zero"] is True


@pytest.mark.skipif(not (RAW_L / "DEMO_L.xpt").exists(), reason="2021-2023 files are not downloaded")
def test_cycle_l_builds_with_the_documented_gaps(mod):
    df = mod.build_cycle_l(RAW_L)
    assert df["CYCLE"].eq("L").all() and df["LBXTR"].equals(df["LBXTLG"]) and df["BPQ040A"].equals(df["BPQ150"])
    assert df[["MCQ300A", "MCQ300C", "PAQ605"]].isna().all().all()
    assert df["RIDAGEYR"].ge(0).all() and df["WTMEC2YR"].notna().all()
