r"""Blank-input-aware and 60+ conformal sets (protocol: paper/PROTOCOL_MASK_AWARE_CONFORMAL.md incl. Amendment 1, committed before scoring).

Only the thresholds that turn a probability into a set change; the model's probabilities do not.

  --stage dev    going forward in time on training cycles only: calibrate D-F score G, D-G score H, D-H score I; results pooled.
                 Decides whether Stage 2 may run.
  --stage final  calibrate on cycles D-I, score cycle J ONCE with the committed strict model (a comparison set, not an untouched test).

Run from the repository root:  .venv\Scripts\python scripts\evaluate_mask_conformal.py --stage dev
Refuses to overwrite --out. A --quick run only tests the code; its numbers are not reportable.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import StratifiedKFold

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.features import select_features
from data_preprocessing.nhanes import build_dataset
from models.cascade import CascadeModel, xgb_factory
from models.conformal import covariate_shift_weights
from models.conformal_masked import (
    GROUP_NAMES,
    MaskedConformal,
    blank_groups,
    mask_frame,
    pattern_of,
)
from models.train import split

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "models" / "artifacts" / "strict" / "bundle.joblib"
ALPHA, N_FOLDS, RANDOM_SEED, P_BLANK = 0.1, 5, 20261222, 0.3
MIN_GROUP = 100
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black", 5: "Other / multiracial"}
ROLLING = [("G", ["D", "E", "F"]), ("H", ["D", "E", "F", "G"]), ("I", ["D", "E", "F", "G", "H"])]   # (held-out cycle, calibration cycles)

# The eight nested scenarios of the earlier blank-input test (paper Table 22), as patterns of blank groups.
NESTED = {
    "S0": [], "S1": GROUP_NAMES[:1], "S2": GROUP_NAMES[:2], "S3": GROUP_NAMES[:3], "S4": GROUP_NAMES[:4],
    "S5": GROUP_NAMES[:6], "S6": GROUP_NAMES[:7], "S7": GROUP_NAMES[:8],
}
NESTED_PATTERN = {k: pattern_of(v) for k, v in NESTED.items()}
REPAIRS = ("blank-aware", "blank-aware + 60+")

# Statements fixed in the protocol.
COV_NESTED_MIN, COV_RANDOM_MEAN_MIN, COV_S0_MIN = 0.88, 0.89, 0.89
MAX_EXTRA_UNCERTAIN, OLDER_COV_MIN, MAX_GROUP_LOSS = 0.05, 0.90, 0.02


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def random_patterns(n: int) -> list[int]:
    rng = np.random.RandomState(RANDOM_SEED)
    seen, out = set(NESTED_PATTERN.values()), []
    for _ in range(n):
        p = sum(1 << i for i in range(len(GROUP_NAMES)) if rng.rand() < P_BLANK)
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def group_labels(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "sex": df["SEX_MALE"].map({0.0: "female", 1.0: "male"}),
        "age": pd.cut(df["RIDAGEYR"], [20, 40, 60, 200], right=False, labels=["20-39", "40-59", "60+"]).astype(object),
        "ethnicity": df["RIDRETH1"].map(RACE),
        "BMI": pd.cut(df["BMXBMI"], [0, 25, 30, 100], right=False, labels=["<25", "25-29.9", "30+"]).astype(object),
    }


def cross_fit(cal: pd.DataFrame, params: dict, patterns: list[int], folds: int) -> dict[int, np.ndarray]:
    """Held-out probabilities of every calibration row with each pattern of inputs blank (cascade refitted on the other folds)."""
    Y = cal[list(TARGETS)].astype(int)
    key = Y["diabetes"] * 4 + Y["hypertension"] * 2 + Y["cvd"]
    out = {p: np.zeros((len(cal), len(TARGETS)), dtype=np.float32) for p in patterns}
    for k, (tr, te) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=SEED).split(cal, key)):
        t0 = time.time()
        model = CascadeModel(xgb_factory(params), "strict").fit(cal.iloc[tr], Y.iloc[tr])
        held = cal.iloc[te]
        for p in patterns:
            out[p][te] = model.predict_proba(mask_frame(held, p))[list(TARGETS)].to_numpy()
        log(f"  fold {k + 1}/{folds} done in {time.time() - t0:.0f}s")
    return out


def summarise(sets: dict[str, np.ndarray], Y: pd.DataFrame) -> dict[str, Any]:
    cov = {t: sets[t][np.arange(len(Y)), Y[t].to_numpy().astype(int)] for t in TARGETS}
    joint = np.column_stack([cov[t] for t in TARGETS]).all(axis=1)
    return {"coverage": {t: float(cov[t].mean()) for t in TARGETS}, "coverage_joint": float(joint.mean()),
            "uncertain": {t: float(sets[t].all(axis=1).mean()) for t in TARGETS},
            "mean_set_size": {t: float(sets[t].sum(axis=1).mean()) for t in TARGETS}}


def group_coverage(sets: dict[str, np.ndarray], Y: pd.DataFrame, groups: dict[str, pd.Series]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fam, lab in groups.items():
        for g in sorted(lab.dropna().unique()):
            m = (lab == g).to_numpy()
            if m.sum() < MIN_GROUP:
                continue
            out[f"{fam}: {g}"] = {"n": int(m.sum()), **{t: float(sets[t][m][np.arange(m.sum()), Y[t].to_numpy()[m].astype(int)].mean())
                                                         for t in TARGETS}}
    return out


def calibrate(cal: pd.DataFrame, test: pd.DataFrame, params: dict, patterns: list[int], folds: int,
              cache: Path | None) -> tuple[dict[str, MaskedConformal], dict[str, float]]:
    """Cross-fitted, covariate-shift-weighted thresholds for the three variants."""
    if cache and cache.exists():
        z = np.load(cache)
        scores = {p: z[f"p{p}"] for p in patterns}
        log(f"cross-fitted scores read from {cache}")
    else:
        scores = cross_fit(cal, params, patterns, folds)
        if cache:
            np.savez_compressed(cache, **{f"p{p}": a for p, a in scores.items()})
    used = sorted({c for t in TARGETS for c in select_features(t, "strict")} & set(cal.columns))
    weights, new_weight = covariate_shift_weights(cal[used], test[used])
    Ycal, age = cal[list(TARGETS)].astype(int), cal["RIDAGEYR"].to_numpy()
    models = {
        "shipped-style": MaskedConformal(ALPHA, use_age=False).fit({0: scores[0]}, Ycal, age, weights, new_weight),
        "blank-aware": MaskedConformal(ALPHA, use_age=False).fit(scores, Ycal, age, weights, new_weight),
        "blank-aware + 60+": MaskedConformal(ALPHA, use_age=True).fit(scores, Ycal, age, weights, new_weight),
    }
    return models, {"n": len(cal), "effective_n": float(weights.sum() ** 2 / (weights ** 2).sum()), "new_weight": float(new_weight)}


def sets_for_cycle(models: dict[str, MaskedConformal], model: Any, test: pd.DataFrame, patterns: list[int],
                   shipped: Any | None) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    out: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    age = test["RIDAGEYR"].to_numpy()
    for p in patterns:
        P = model.predict_proba(mask_frame(test, p))
        for name, conf in models.items():
            out[(name, p)] = conf.sets(P, 0 if name == "shipped-style" else p, age)   # shipped-style: thresholds of complete records
        if shipped is not None:
            out[("shipped (committed)", p)] = shipped.sets(P)
    return out


def pool(parts: list[dict[tuple[str, int], dict[str, np.ndarray]]]) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    return {k: {t: np.concatenate([part[k][t] for part in parts]) for t in TARGETS} for k in parts[0]}


def evaluate(sets: dict[tuple[str, int], dict[str, np.ndarray]], Y: pd.DataFrame, groups: dict[str, pd.Series]) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for (name, p), s in sets.items():
        res.setdefault(name, {})[str(p)] = summarise(s, Y)
    res["group_coverage_S0"] = {name: group_coverage(s, Y, groups) for (name, p), s in sets.items() if p == 0}
    return res


def statements(res: dict[str, Any], rand: list[int], reference: str) -> dict[str, Any]:
    """The pass/fail statements of the protocol, per repair variant, against `reference` (the shipped sets or their stand-in)."""
    out: dict[str, Any] = {}
    for v in REPAIRS:
        r = res[v]
        cov_nested = {t: {s: r[str(NESTED_PATTERN[s])]["coverage"][t] for s in NESTED} for t in TARGETS}
        rand_mean = {t: float(np.mean([r[str(p)]["coverage"][t] for p in rand])) if rand else float("nan") for t in TARGETS}
        s1 = all(c >= COV_NESTED_MIN for t in TARGETS for c in cov_nested[t].values()) and (not rand or all(
            rand_mean[t] >= COV_RANDOM_MEAN_MIN for t in TARGETS))
        s0, ref0 = r["0"], res[reference]["0"]
        s2 = all(s0["coverage"][t] >= COV_S0_MIN for t in TARGETS) and all(
            s0["uncertain"][t] <= ref0["uncertain"][t] + MAX_EXTRA_UNCERTAIN for t in TARGETS)
        gc, gref = res["group_coverage_S0"][v], res["group_coverage_S0"][reference]
        older = {t: gc["age: 60+"][t] for t in TARGETS}
        losses = {t: max(gref[g][t] - gc[g][t] for g in gc if g in gref) for t in TARGETS}
        worst = {t: max((g for g in gc if g in gref), key=lambda g, t=t: gref[g][t] - gc[g][t]) for t in TARGETS}
        s3 = all(older[t] >= OLDER_COV_MIN for t in ("diabetes", "cvd")) and all(losses[t] <= MAX_GROUP_LOSS for t in TARGETS)
        out[v] = {
            "1_blanks": {"holds": bool(s1), "min_nested_coverage": {t: min(cov_nested[t].values()) for t in TARGETS},
                         "mean_random_coverage": rand_mean, "n_random_patterns": len(rand),
                         "nested_below_0.90": {t: [s for s, c in cov_nested[t].items() if c < 0.90] for t in TARGETS},
                         "nested_below_0.88": {t: [s for s, c in cov_nested[t].items() if c < COV_NESTED_MIN] for t in TARGETS}},
            "2_complete_records": {"holds": bool(s2), "coverage": s0["coverage"], "uncertain": s0["uncertain"],
                                   "reference_uncertain": ref0["uncertain"]},
            "3_age_60_plus": {"holds": bool(s3), "coverage_60_plus": older, "worst_group_loss_vs_reference": losses,
                              "worst_group": worst},
            "reported_only": {"uncertain_by_scenario": {s: r[str(NESTED_PATTERN[s])]["uncertain"] for s in NESTED}},
        }
    a, b = out["blank-aware"], out["blank-aware + 60+"]

    def ok(x: dict[str, Any]) -> bool:
        return bool(x["1_blanks"]["holds"] and x["2_complete_records"]["holds"])

    if ok(b) and b["3_age_60_plus"]["holds"]:
        decision = "blank-aware + 60+"
    elif ok(a):
        decision = "blank-aware"
    else:
        decision = "none (keep the shipped sets)"
    out["decision"] = decision
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev", "final"), required=True)
    ap.add_argument("--quick", action="store_true", help="small run to test the code; numbers are not for reporting")
    ap.add_argument("--random-patterns", type=int, default=40)
    ap.add_argument("--cache", type=Path, default=None, help="optional path stem for the cross-fitted scores (.npz per held-out cycle)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    stem = "mask_conformal_dev" if args.stage == "dev" else "mask_conformal"
    out_path = args.out or ROOT / "reports" / f"{stem}_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    if not (ROOT / "paper" / "PROTOCOL_MASK_AWARE_CONFORMAL.md").exists():
        raise SystemExit("paper/PROTOCOL_MASK_AWARE_CONFORMAL.md is missing: the protocol must exist before scoring")
    logging.disable(logging.WARNING)
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    train, jtest = split(build_dataset(ROOT / "data" / "raw"))
    n_random = 5 if args.quick else args.random_patterns
    folds = 3 if args.quick else N_FOLDS
    rand = random_patterns(n_random)
    patterns = sorted(set(NESTED_PATTERN.values()) | set(rand))
    if args.stage == "dev":
        jobs = [(held, train[train["CYCLE"].isin(cals)].reset_index(drop=True), train[train["CYCLE"] == held].reset_index(drop=True))
                for held, cals in ROLLING]
        bundle = None
    else:
        jobs = [("J", train, jtest)]
        bundle = joblib.load(BUNDLE)
    parts, Ys, tests, calib = [], [], [], {}
    for held, cal, test in jobs:
        if args.quick:
            cal, test = cal.sample(6000, random_state=SEED).reset_index(drop=True), test.sample(1500, random_state=SEED).reset_index(drop=True)
        log(f"calibrate on {len(cal):,} adults (cycles {sorted(cal['CYCLE'].unique())}), score {len(test):,} adults of cycle {held}; "
            f"{len(patterns)} patterns ({len(rand)} random); {folds} folds")
        cache = Path(f"{args.cache}_{held}.npz") if args.cache and not args.quick else None
        models, info = calibrate(cal, test, params, patterns, folds, cache)
        calib[held] = info
        if bundle is None:
            model, shipped = CascadeModel(xgb_factory(params), "strict").fit(cal, cal[list(TARGETS)].astype(int)), None
        else:
            model, shipped = bundle["model"], bundle["conformal"]
        parts.append(sets_for_cycle(models, model, test, patterns, shipped))
        Ys.append(test[list(TARGETS)].astype(int))
        tests.append(test)
    Y = pd.concat(Ys, ignore_index=True)
    groups = group_labels(pd.concat(tests, ignore_index=True))
    reference = "shipped-style" if bundle is None else "shipped (committed)"
    res = evaluate(pool(parts), Y, groups)
    res["statements"] = statements(res, rand, reference)
    res["patterns"] = {"nested": {s: {"pattern": NESTED_PATTERN[s], "blank_groups": NESTED[s]} for s in NESTED},
                       "random": [{"pattern": p, "blank_groups": blank_groups(p)} for p in rand]}
    res["calibration"] = calib
    res["held_out_cycles"] = {held: len(t) for (held, _, _), t in zip(jobs, tests, strict=True)}
    if args.stage == "dev":
        res["go_to_stage_2"] = bool(res["statements"]["blank-aware"]["1_blanks"]["holds"])
    for v in (reference, *REPAIRS):
        print(f"\n{v}")
        for s in NESTED:
            x = res[v][str(NESTED_PATTERN[s])]
            print(f"  {s} coverage " + " / ".join(f"{x['coverage'][t]:.3f}" for t in TARGETS) + "   uncertain "
                  + " / ".join(f"{100 * x['uncertain'][t]:.0f}%" for t in TARGETS))
    st = res["statements"]
    print("\nstatements (1 blanks, 2 complete records, 3 age 60+):")
    for v in REPAIRS:
        print(f"  {v}: " + ", ".join(f"{k[0]}={st[v][k]['holds']}" for k in ("1_blanks", "2_complete_records", "3_age_60_plus")))
    print(f"decision: {st['decision']}" + (f"   go to stage 2: {res['go_to_stage_2']}" if args.stage == "dev" else ""))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "stage": args.stage,
        "n_test": len(Y), "folds": folds, "protocol": "paper/PROTOCOL_MASK_AWARE_CONFORMAL.md (Amendment 1)",
        "environment": f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
                       f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}",
        "results": res}, indent=1), encoding="utf-8")
    log(f"written {out_path}" + ("  (QUICK: not reportable)" if args.quick else ""))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
