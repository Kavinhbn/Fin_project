"""Guards for scripts/evaluate_earlier_cycles.py: harmonisation of NHANES 1999-2004 (cycles A-C). No model is scored on cycles A-C here."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RAW_EARLY = Path(__file__).resolve().parents[1] / "data" / "raw_1999"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("evaluate_earlier_cycles", SCRIPTS / "evaluate_earlier_cycles.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_input_sets(mod):
    assert len(mod.V1) == 24 and not set(mod.NO_LONGER_ASKED) & set(mod.V1)
    assert set(mod.V1) - set(mod.V2) == {"LBDHDD", "LBXSCR"} and len(mod.V2) == 22


def test_scoring_reuses_the_frozen_code_with_this_protocols_v2(mod):
    mod.configure_scoring()
    assert mod.euc.MODELS["cascade V2"] == (mod.V2, "cascade")
    assert "HDL and creatinine" in mod.euc.PAIR_MEANING[("cascade V1", "cascade V2")]


def test_creatinine_correction_touches_only_cycle_a_and_leaves_the_input_alone(mod):
    df = pd.DataFrame({"CYCLE": ["A", "A", "B", "C"], "LBXSCR": [1.0, 2.0, 1.0, 2.0]})
    out = mod.correct_creatinine_1999(df)
    assert out["LBXSCR"].tolist() == pytest.approx([1.013 + 0.147, 2 * 1.013 + 0.147, 1.0, 2.0])
    assert df["LBXSCR"].tolist() == [1.0, 2.0, 1.0, 2.0]


def test_early_cycle_loader_renames_hdl_and_creatinine_and_keeps_absent_inputs_missing(mod, monkeypatch, tmp_path):
    def fake_read_sas(path, format="xport"):
        comp = Path(path).name.rsplit("_", 1)[0]
        letter = Path(path).stem.rsplit("_", 1)[1]
        cols = {c for c in mod.nhanes.COMPONENTS.get(comp, ["SEQN"]) if c != "SEQN"} | set(mod.WEIGHT_COLS)
        if comp == "TCHOL":                               # the cholesterol file carries HDL under the name of its cycle
            cols = {"LBXTC", {"A": "LBDHDL", "B": "LBDHDL", "C": "LBXHDD"}[letter]}
        if comp == "BIOPRO" and letter == "B":
            cols = (cols - {"LBXSCR"}) | {"LBDSCR"}
        if comp in {"MCQ", "PAQ"}:                        # family history and PAQ605 do not exist in the early files
            cols = {c for c in cols if c not in {"MCQ300A", "MCQ300C", "PAQ605"}}
        return pd.DataFrame({"SEQN": [1.0, 2.0, 2.0], **{c: [10.0, 20.0, 99.0] for c in cols}})

    monkeypatch.setattr(mod.pd, "read_sas", fake_read_sas)
    for letter in "ABC":
        df = mod.load_early_cycle(letter, tmp_path)
        assert df["SEQN"].tolist() == [1.0, 2.0] and df["CYCLE"].eq(letter).all()
        assert df["LBDHDD"].tolist() == [10.0, 20.0] and df["LBXSCR"].tolist() == [10.0, 20.0]
        assert df[["MCQ300A", "MCQ300C", "PAQ605"]].isna().all().all()
        assert df["WTMEC2YR"].tolist() == [10.0, 20.0]


def test_schema_problems_name_a_missing_column_and_a_changed_type(mod):
    ref = pd.DataFrame({c: [1.0, 2.0] for c in [*mod.euc.FULL, *mod.TARGETS, *mod.WEIGHT_COLS,
                                                 "BPQ040A", "BPQ020", "BMXBMI", "LBXGH", "LBXGLU", "SBP_MEAN"]})
    ref["CYCLE"] = "D"
    assert mod.schema_problems(ref, ref) == []
    broken = ref.drop(columns=["LBXTC"]).assign(RIDAGEYR=["a", "b"])
    problems = mod.schema_problems(broken, ref)
    assert "missing column LBXTC" in problems and any("RIDAGEYR" in p for p in problems)


@pytest.mark.skipif(not (RAW_EARLY / "DEMO_A.xpt").exists(), reason="1999-2004 files are not downloaded")
def test_real_early_files_build_with_the_documented_gaps(mod):
    df = mod.build_early_dataset(RAW_EARLY)
    assert set(df["CYCLE"]) == {"A", "B", "C"} and len(df) > 14000 and df["RIDAGEYR"].ge(20).all()
    assert df[mod.NO_LONGER_ASKED].isna().all().all()
    assert df["WTMEC2YR"].notna().all() and df["ACR"].notna().mean() > 0.8
    strata = df.groupby("CYCLE")["SDMVSTRA"].agg(["min", "max"])
    assert strata.loc["A", "max"] < strata.loc["B", "min"] and strata.loc["B", "max"] < strata.loc["C", "min"]   # strata never shared across cycles
    medians = df.groupby("CYCLE")["LBXSCR"].median()
    assert abs(medians["A"] - medians["B"]) < 0.1                    # after the CDC correction, cycle A is on the same scale as B and C
    assert not np.isnan(df[list(mod.TARGETS)].to_numpy(dtype=float)).any()
