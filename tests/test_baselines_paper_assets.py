"""The paper tables for the neural models and risk scores must come only from a complete, full (not --quick) Colab run."""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


@pytest.fixture(scope="module")
def assets():
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location("make_paper_assets_for_test", SCRIPTS / "make_paper_assets.py")
        assert spec and spec.loader
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(SCRIPTS))
    return m


def _good() -> dict:
    per = {t: {"auroc": 0.8, "auprc": 0.5, "brier": 0.1, "ece": 0.01} for t in ("diabetes", "hypertension", "cvd")}
    model = {"status": "ok", "per_label": per, "macro_auroc": 0.8, "macro_auroc_ci95": [0.79, 0.81], "macro_ece": 0.01,
             "cascade_minus_this": {"difference": 0.01, "ci95": [0.0, 0.02]}}
    score = {"status": "ok", "age_range": [40, 79], "n_rows": 100, "share_of_test": 0.5, "cvd_prevalence": 0.1,
             "auroc": {k: 0.7 for k in ("score", "xgboost_cascade", "logistic_regression", "age_sex_bmi")},
             "auroc_ci95": {k: [0.6, 0.8] for k in ("score", "xgboost_cascade", "logistic_regression", "age_sex_bmi")},
             "cascade_minus_score": {"difference": 0.05, "ci95": [0.01, 0.09]}}
    return {"quick_mode": False, "resamples": 1000, "n_test": 5525,
            "models": {"a": copy.deepcopy(model), "b": copy.deepcopy(model)},
            "clinical_scores": {"pce": copy.deepcopy(score), "framingham": copy.deepcopy(score)}}


def _run(assets, monkeypatch, tmp_path: Path, files: dict[str, dict]):
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(assets, "R", tmp_path)
    return assets.baselines_run()


def test_complete_full_run_is_accepted(assets, monkeypatch, tmp_path):
    assert _run(assets, monkeypatch, tmp_path, {"baselines_positioning_20261221_000000.json": _good()})["resamples"] == 1000


def test_quick_run_is_refused(assets, monkeypatch, tmp_path):
    quick = _good() | {"quick_mode": True}
    with pytest.raises(FileNotFoundError):
        _run(assets, monkeypatch, tmp_path, {"baselines_positioning_20261221_000000.json": quick})


def test_a_model_that_did_not_run_is_refused(assets, monkeypatch, tmp_path):
    bad = _good()
    bad["models"]["a"]["status"] = "NOT RUN: import failed"
    with pytest.raises(FileNotFoundError):
        _run(assets, monkeypatch, tmp_path, {"baselines_positioning_20261221_000000.json": bad})


def test_a_score_that_did_not_run_is_refused(assets, monkeypatch, tmp_path):
    bad = _good()
    bad["clinical_scores"]["framingham"]["status"] = "NOT RUN"
    with pytest.raises(FileNotFoundError):
        _run(assets, monkeypatch, tmp_path, {"baselines_positioning_20261221_000000.json": bad})


def test_newest_complete_run_wins_over_a_newer_quick_run(assets, monkeypatch, tmp_path):
    older = _good() | {"resamples": 1000}
    newer_quick = _good() | {"quick_mode": True, "resamples": 5}
    got = _run(assets, monkeypatch, tmp_path, {"baselines_positioning_20261221_000000.json": older,
                                               "baselines_positioning_20261222_000000.json": newer_quick})
    assert got["resamples"] == 1000
