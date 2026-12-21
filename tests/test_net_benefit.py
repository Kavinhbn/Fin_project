"""Guards for scripts/analyze_net_benefit.py: the net-benefit arithmetic and the paired comparison (no real data needed)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def mod():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("analyze_net_benefit", SCRIPTS / "analyze_net_benefit.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_net_benefit_matches_the_textbook_formula(mod):
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    flagged = np.array([1, 0, 1, 1, 0, 0, 0, 0, 0, 0], dtype=bool)          # 1 true catch, 2 false alarms
    assert mod.net_benefit(y, flagged, 0.2) == pytest.approx(1 / 10 - 2 / 10 * 0.2 / 0.8)
    assert mod.net_benefit(y, np.zeros(10, dtype=bool), 0.2) == 0.0           # flagging nobody is worth exactly zero


def test_treat_all_equals_prevalence_minus_weighted_false_alarms(mod):
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert mod.treat_all(y, 0.25) == pytest.approx(0.3 - 0.7 * 0.25 / 0.75)


def test_tests_avoided_is_zero_when_the_model_is_no_better_than_testing_everybody(mod):
    assert mod.tests_avoided_per_100(0.12, 0.12, 0.2) == 0.0
    assert mod.tests_avoided_per_100(0.12, 0.10, 0.2) == pytest.approx(100 * 0.02 / 0.25)


def test_a_good_model_beats_testing_all_and_a_noise_score_at_every_threshold(mod):
    rng = np.random.default_rng(0)
    y = (rng.uniform(size=3000) < 0.25).astype(int)
    good = np.clip(0.1 + 0.7 * y + rng.normal(0, 0.1, y.size), 0, 1)
    noise = rng.uniform(size=y.size)
    preds = {"age + sex + BMI": noise, "logistic, all inputs": noise, "XGBoost, all inputs": good}
    draws = [rng.integers(0, y.size, y.size) for _ in range(40)]
    out = mod.curve(y, preds, draws)
    assert set(out["thresholds"]) == {f"{p:.2f}" for p in mod.THRESHOLDS}
    for row in out["thresholds"].values():
        assert row["XGBoost, all inputs"]["net_benefit"] > max(0.0, row["treat_all"])
        assert row["xgboost_minus"]["age + sex + BMI"]["interval_above_zero"]
        assert row["xgboost_minus"]["treat_all"]["difference"] == pytest.approx(row["XGBoost, all inputs"]["net_benefit"] - row["treat_all"])


def test_simple_score_uses_only_three_hand_computable_inputs(mod):
    assert mod.SIMPLE == ["RIDAGEYR", "SEX_MALE", "BMXBMI"]


def test_screening_table_ranks_by_risk_and_compares_with_the_same_resamples(mod):
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=2000) < 0.1).astype(int)
    good = y + rng.normal(0, 0.5, y.size)
    noise = rng.normal(size=y.size)
    preds = {"age + sex + BMI": noise, "logistic, all inputs": noise, "XGBoost, all inputs": good}
    draws = [rng.integers(0, y.size, y.size) for _ in range(40)]
    out = mod.screening_table(y, preds, draws)
    assert out["cases"] == int(y.sum()) and set(out["top_share"]) == {f"{q:.2f}" for q in mod.FLAG_SHARES}
    for row in out["top_share"].values():
        assert row["XGBoost, all inputs"]["sensitivity"] > row["age + sex + BMI"]["sensitivity"]
        assert row["xgboost_minus"]["age + sex + BMI"]["interval_above_zero"]
