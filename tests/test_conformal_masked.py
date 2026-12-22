"""models/conformal_masked.py: patterns of blank inputs and the per-pattern, per-age conformal thresholds."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from common.config import TARGETS
from models.conformal import ConformalSets
from models.conformal_masked import (
    GROUP_NAMES,
    GROUPS,
    N_PATTERNS,
    MaskedConformal,
    blank_groups,
    mask_frame,
    pattern_columns,
    pattern_of,
    pattern_of_row,
)


def test_pattern_numbers_round_trip_and_cover_every_group_once():
    assert N_PATTERNS == 256 and len(GROUP_NAMES) == 8
    cols = [c for g in GROUPS.values() for c in g]
    assert len(cols) == len(set(cols)), "an input is in two groups"
    for p in (0, 1, 5, 127, 255):
        assert pattern_of(blank_groups(p)) == p
    assert pattern_columns(1) == ["ACR"] and pattern_columns(0) == []
    with pytest.raises(KeyError):
        pattern_of(["not a group"])


def test_mask_frame_blanks_only_the_group_and_leaves_the_original_alone():
    df = pd.DataFrame({"ACR": [1.0, 2.0], "LBXHGB": [3.0, 4.0], "RIDAGEYR": [50.0, 60.0]})
    out = mask_frame(df, pattern_of(["urine"]))
    assert out["ACR"].isna().all() and out["LBXHGB"].tolist() == [3.0, 4.0] and out["RIDAGEYR"].tolist() == [50.0, 60.0]
    assert df["ACR"].tolist() == [1.0, 2.0]
    assert mask_frame(df, 0).equals(df)


def test_pattern_of_row_calls_a_group_blank_only_when_all_its_inputs_are_missing():
    full = dict.fromkeys(GROUPS["blood count"], 1.0)
    assert pattern_of_row(full) & (1 << GROUP_NAMES.index("blood count")) == 0
    assert pattern_of_row({}) == N_PATTERNS - 1                       # nothing given: every group blank
    partly = dict.fromkeys(GROUPS["blood count"][:3]) | {GROUPS["blood count"][3]: 5.0}
    assert pattern_of_row(partly) & (1 << GROUP_NAMES.index("blood count")) == 0
    nan_all = dict.fromkeys(GROUPS["blood count"], float("nan"))
    assert pattern_of_row(nan_all) & (1 << GROUP_NAMES.index("blood count")) != 0


def _data(n: int, seed: int = 0):
    rng = np.random.RandomState(seed)
    P = rng.rand(n, 3)
    Y = pd.DataFrame({t: (rng.rand(n) < P[:, j]).astype(int) for j, t in enumerate(TARGETS)})
    return P, Y, rng.randint(20, 80, n).astype(float)


def test_one_pattern_without_age_cells_gives_exactly_the_plain_conformal_thresholds():
    P, Y, age = _data(4000)
    mc = MaskedConformal(0.1, use_age=False).fit({0: P}, Y, age, None)
    plain = ConformalSets(0.1).fit(pd.DataFrame(P, columns=list(TARGETS)), Y)
    for t in TARGETS:
        for c in (0, 1):
            assert mc.q_[0][t][(0, c)] == pytest.approx(plain.q_[t][c])


def test_the_60_plus_cell_is_calibrated_on_older_adults_only_and_everyone_else_keeps_the_all_adult_thresholds():
    rng = np.random.RandomState(1)
    n = 30000
    age = rng.randint(20, 80, n).astype(float)
    # older adults are harder: their probabilities are less informative, so one pooled threshold under-covers them
    sharp = np.where(age >= 60, 0.6, 1.0)
    true_p = rng.rand(n)
    y = (rng.rand(n) < true_p).astype(int)
    p = 0.5 + (true_p - 0.5) * sharp
    P = np.column_stack([p, p, p])
    Y = pd.DataFrame({t: y for t in TARGETS})
    pooled_m = MaskedConformal(0.1, use_age=False).fit({0: P}, Y, age, None)
    mc = MaskedConformal(0.1, use_age=True).fit({0: P}, Y, age, None)
    assert set(mc.q_[0]["hypertension"]) == {(0, 0), (0, 1)}               # hypertension keeps one cell
    assert set(mc.q_[0]["diabetes"]) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for c in (0, 1):                                                       # cell 0 is the all-adult threshold, unchanged
        assert mc.q_[0]["diabetes"][(0, c)] == pytest.approx(pooled_m.q_[0]["diabetes"][(0, c)])
    Pdf = pd.DataFrame(P, columns=list(TARGETS))
    old = age >= 60
    cov, pooled = mc.covered(Pdf, Y, 0, age), pooled_m.covered(Pdf, Y, 0, age)
    assert cov["diabetes"][old].mean() == pytest.approx(0.9, abs=0.02)
    assert abs(pooled["diabetes"][old].mean() - 0.9) > abs(cov["diabetes"][old].mean() - 0.9)   # the cell helps older adults
    assert np.array_equal(cov["diabetes"][~old], pooled["diabetes"][~old])                       # and changes nothing for the others
    assert np.array_equal(cov["hypertension"], pooled["hypertension"])


def test_a_pattern_that_was_not_calibrated_is_refused():
    P, Y, age = _data(500)
    mc = MaskedConformal(0.1).fit({0: P}, Y, age, None)
    with pytest.raises(KeyError):
        mc.sets(pd.DataFrame(P, columns=list(TARGETS)), 3, age)


def test_each_pattern_gets_its_own_thresholds():
    P, Y, age = _data(3000)
    P2 = np.clip(P * 0.5 + 0.25, 0, 1)                                   # a flatter, less sure model when something is blank
    mc = MaskedConformal(0.1, use_age=False).fit({0: P, 1: P2}, Y, age, None)
    assert mc.q_[0]["diabetes"][(0, 1)] != mc.q_[1]["diabetes"][(0, 1)]
