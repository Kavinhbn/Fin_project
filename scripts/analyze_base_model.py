r"""Deeper analysis of the BASE model (diabetes, hypertension, CVD) and tests of three improvement ideas.

Everything here uses the TRAINING cycles D-I (2005-2016) only. Cycle J (2017-18) and cycle L (2021-23) are never read, so nothing
below can be chosen by looking at them. Leave-one-cycle-out: each cycle is predicted by a model trained on the other five, so every
row is scored by a model that never saw its cycle (the same design as scripts/evaluate_input_selection.py).

Models are the per-disease XGBoost heads of the shipped cascade (strict mode, hyper-parameters of reports/best_params.json). The
diabetes and hypertension heads are exactly the cascade's first level; the CVD head is the independent version (the cascade adds
the two mediator probabilities and was equal on accuracy), so CVD numbers here are a close proxy, not the shipped head.

Parts
  1 per-cycle accuracy of the base heads (how stable is it?)
  2 subgroup accuracy and calibration (sex, age band, ethnicity, BMI band)
  3 label certainty: how many 'no' labels rest on a self-report with no measurement (the label noise seen in cycle L)
  4 learning curve (would more rows help, or only better inputs?)
  5 candidate improvements, each against the base, with ONE rule fixed in advance:
      adopt only if macro AUROC improves in ALL 6 held-out cycles AND the paired 95% bootstrap interval excludes zero
      (capacity settings: the same rule per disease head). Nothing else is adopted, whatever its point estimate.
        a) derived clinical features (eGFR, non-HDL, TC/HDL, TG/HDL, AST/ALT, BUN/creatinine), computed from inputs already collected
        b) averaging 5 XGBoost seeds (less variance)
        c) per-disease model capacity (tree depth 3, 4, 8 with the number of trees rescaled) instead of one shared setting

Disclosure: the idea of looking at label certainty and at hypertension was prompted by the cycle-L result of the old model. The
selection itself uses only D-I.

Colab:  !git clone --depth 1 https://github.com/Kavinhbn/Fin_project && python Fin_project/scripts/analyze_base_model.py
It downloads the public CDC files for cycles D-I and prints a block between PASTE FROM HERE / PASTE TO HERE. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_URL = "https://github.com/Kavinhbn/Fin_project"


def find_or_clone_repo() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here.parent, Path.cwd(), Path.cwd() / "Fin_project"):
        if (cand / "data_preprocessing" / "nhanes.py").exists():
            return cand
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "Fin_project"], check=True)
    return Path.cwd() / "Fin_project"


ROOT = find_or_clone_repo()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import sklearn
import xgboost
from evaluate_untouched_cycle import ci95, ensure_files
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import features, nhanes
from data_preprocessing.labels import build_labels
from models.cascade import xgb_factory

RAW = ROOT / "data" / "raw"
TRAIN = ["D", "E", "F", "G", "H", "I"]
LABEL = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD"}
FULL = list(features.BASE_FEATURES)
DERIVED = ["EGFR", "NON_HDL", "TC_HDL", "TG_HDL", "AST_ALT", "BUN_CR"]
CAPACITY = {"depth 3": 3, "depth 4": 4, "depth 8": 8}  # the shared setting is depth 6 with 456 trees; trees are rescaled by 6/depth
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black", 5: "Other / multiracial"}
MIN_GROUP, MIN_CLASS = 300, 30


# ------------------------------------------------------------------------------------------------ data
def _ratio(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0)).replace([np.inf, -np.inf], np.nan)


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Clinical ratios and eGFR from inputs the app already collects. None uses glucose, HbA1c or blood pressure (label-defining)."""
    out = df.copy()
    male = out["SEX_MALE"].eq(1).to_numpy()
    ratio = out["LBXSCR"].where(out["LBXSCR"] > 0) / np.where(male, 0.9, 0.7)  # CKD-EPI 2021 (race-free), creatinine in mg/dL
    alpha = np.where(male, -0.302, -0.241)
    out["EGFR"] = (142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.2 * 0.9938 ** out["RIDAGEYR"]
                   * np.where(male, 1.0, 1.012))
    out["NON_HDL"] = out["LBXTC"] - out["LBDHDD"]
    out["TC_HDL"] = _ratio(out["LBXTC"], out["LBDHDD"])
    out["TG_HDL"] = _ratio(out["LBXTR"], out["LBDHDD"])
    out["AST_ALT"] = _ratio(out["LBXSASSI"], out["LBXSATSI"])
    out["BUN_CR"] = _ratio(out["LBXSBU"], out["LBXSCR"])
    return out


def load_training(quick: bool) -> pd.DataFrame:
    letters = {k: v for k, v in nhanes.CYCLES.items() if k in TRAIN}
    ensure_files([(c, letter, int(years.split("-")[0])) for letter, years in letters.items() for c in nhanes.COMPONENTS], RAW)
    raw = nhanes.load_all(RAW, cycles=TRAIN)
    raw = raw[raw["RIDAGEYR"] >= nhanes.MIN_AGE].reset_index(drop=True)
    df = add_derived(nhanes.recode(build_labels(raw)))
    if quick:
        df = df.sample(4000, random_state=SEED)
    return df.reset_index(drop=True)


@contextmanager
def use_inputs(cols: list[str]):
    old = list(features.BASE_FEATURES)
    features.BASE_FEATURES[:] = cols
    try:
        yield
    finally:
        features.BASE_FEATURES[:] = old


def head_cols(df: pd.DataFrame, target: str) -> list[str]:
    return [c for c in features.select_features(target, "strict") if c in df.columns]


def make_clf(params: dict[str, Any], seed: int):
    return xgb_factory(params)().set_params(random_state=seed)


# ------------------------------------------------------------------------------------------------ models
def loco_predict(df: pd.DataFrame, inputs: list[str], params: dict[str, dict[str, Any]], seeds: tuple[int, ...] = (SEED,)) -> pd.DataFrame:
    """Predictions for every row from models trained on the other five cycles (strict mode, one XGBoost per disease)."""
    pred = pd.DataFrame(np.nan, index=df.index, columns=list(TARGETS))
    for held in TRAIN:
        fit, val = df[df["CYCLE"] != held], df[df["CYCLE"] == held]
        with use_inputs(inputs):
            for t in TARGETS:
                cols = head_cols(df, t)
                probs = [make_clf(params[t], s).fit(fit[cols], fit[t].astype(int)).predict_proba(val[cols])[:, 1] for s in seeds]
                pred.loc[val.index, t] = np.mean(probs, axis=0)
    return pred


def cycle_aucs(df: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    """AUROC per held-out cycle (rows) and disease (columns)."""
    return np.array([[roc_auc_score(df.loc[m, t].astype(int), pred.loc[m, t]) for t in TARGETS] for m in (df["CYCLE"].eq(c) for c in TRAIN)])


def boot_aucs(yv: np.ndarray, pv: np.ndarray, draws: list[np.ndarray]) -> np.ndarray:
    return np.array([[roc_auc_score(yv[d, j], pv[d, j]) for d in draws] for j in range(yv.shape[1])])


def compare(df: pd.DataFrame, base: pd.DataFrame, cand: pd.DataFrame, draws: list[np.ndarray], base_boot: np.ndarray) -> dict[str, Any]:
    """Candidate minus base: pooled AUROC difference with a paired bootstrap, and in how many held-out cycles it improved."""
    yv = df[list(TARGETS)].to_numpy(int)
    gain = cycle_aucs(df, cand) - cycle_aucs(df, base)
    diff_boot = boot_aucs(yv, cand.to_numpy(), draws) - base_boot
    pooled = [roc_auc_score(yv[:, j], cand.iloc[:, j]) - roc_auc_score(yv[:, j], base.iloc[:, j]) for j in range(len(TARGETS))]
    res: dict[str, Any] = {"per_head": {}, "per_cycle_gain": {c: [float(x) for x in g] for c, g in zip(TRAIN, gain, strict=True)}}
    for j, t in enumerate(TARGETS):
        lo, hi = ci95(diff_boot[j])
        n_better = int((gain[:, j] > 0).sum())
        res["per_head"][t] = {"difference": float(pooled[j]), "ci95": [lo, hi], "cycles_improved": n_better,
                              "adopt": bool(n_better == len(TRAIN) and lo > 0)}
    lo, hi = ci95(diff_boot.mean(axis=0))
    n_better = int((gain.mean(axis=1) > 0).sum())
    res["macro"] = {"difference": float(np.mean(pooled)), "ci95": [lo, hi], "cycles_improved": n_better,
                    "adopt": bool(n_better == len(TRAIN) and lo > 0)}
    return res


# ------------------------------------------------------------------------------------------------ diagnostics
def subgroup_table(df: pd.DataFrame, pred: pd.DataFrame, boot: int) -> list[dict[str, Any]]:
    groups = {
        "sex": df["SEX_MALE"].map({0.0: "female", 1.0: "male"}),
        "age": pd.cut(df["RIDAGEYR"], [20, 40, 60, 200], right=False, labels=["20-39", "40-59", "60+"]).astype(object),
        "ethnicity": df["RIDRETH1"].map(RACE),
        "BMI": pd.cut(df["BMXBMI"], [0, 25, 30, 100], right=False, labels=["<25", "25-29.9", "30+"]).astype(object),
    }
    rng = np.random.default_rng(SEED)
    rows = []
    for family, labels in groups.items():
        for level in sorted(labels.dropna().unique()):
            m = (labels == level).to_numpy()
            row: dict[str, Any] = {"family": family, "level": str(level), "n": int(m.sum())}
            if m.sum() < MIN_GROUP:
                rows.append({**row, "skipped": f"fewer than {MIN_GROUP} adults"})
                continue
            for t in TARGETS:
                y, p = df.loc[m, t].astype(int).to_numpy(), pred.loc[m, t].to_numpy()
                cell = {"events": int(y.sum()), "mean_predicted": float(p.mean()), "observed": float(y.mean())}
                if min(y.sum(), len(y) - y.sum()) >= MIN_CLASS:
                    draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
                    ok = [d for d in draws if 0 < y[d].sum() < len(d)]
                    cell.update(auroc=float(roc_auc_score(y, p)), ci95=ci95(np.array([roc_auc_score(y[d], p[d]) for d in ok])))
                row[t] = cell
            rows.append(row)
    return rows


def label_certainty(df: pd.DataFrame, pred: pd.DataFrame) -> dict[str, Any]:
    """Labels of 0 whose measurement is missing: the person said 'no' and nothing was measured to contradict it."""
    unsure = {
        "diabetes": df["diabetes"].eq(0) & df["LBXGH"].isna() & df["LBXGLU"].isna(),
        "hypertension": df["hypertension"].eq(0) & df["SBP_MEAN"].isna() & df["DBP_MEAN"].isna(),
    }
    out: dict[str, Any] = {}
    for t, mask in unsure.items():
        keep = ~mask.to_numpy()
        out[t] = {"unmeasured_negative_share_by_cycle": {c: float(mask[df["CYCLE"] == c].mean()) for c in TRAIN},
                  "auroc_all_rows": float(roc_auc_score(df[t].astype(int), pred[t])),
                  "auroc_without_unmeasured_negatives": float(roc_auc_score(df.loc[keep, t].astype(int), pred.loc[keep, t])),
                  "n_all": len(df), "n_without": int(keep.sum())}
    return out


def learning_curve(df: pd.DataFrame, params: dict[str, dict[str, Any]], fractions: list[float], repeats: int) -> dict[str, Any]:
    fit_all, val = df[df["CYCLE"] != "I"], df[df["CYCLE"] == "I"]
    out: dict[str, Any] = {}
    with use_inputs(FULL):
        for frac in fractions:
            runs = []
            for r in range(1 if frac >= 1 else repeats):
                fit = fit_all if frac >= 1 else fit_all.sample(frac=frac, random_state=SEED + r)
                runs.append([roc_auc_score(val[t].astype(int), make_clf(params[t], SEED).fit(fit[head_cols(df, t)], fit[t].astype(int))
                                           .predict_proba(val[head_cols(df, t)])[:, 1]) for t in TARGETS])
            out[str(frac)] = {"n_train": int(len(fit_all) * min(frac, 1)), **{t: float(np.mean([r[j] for r in runs])) for j, t in enumerate(TARGETS)}}
    return out


# ------------------------------------------------------------------------------------------------ report
def fmt_ci(v: dict[str, Any]) -> str:
    return f"{v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  improved in {v['cycles_improved']}/{len(TRAIN)} cycles"


def show(res: dict[str, Any]) -> list[str]:
    out = ["[1] Base heads, leave-one-cycle-out AUROC (each cycle scored by a model trained on the other five)"]
    out.append("    cycle   " + "  ".join(f"{LABEL[t][:5]:>6s}" for t in TARGETS) + "   macro")
    for c, row in res["base"]["per_cycle"].items():
        out.append(f"    {c:6s}  " + "  ".join(f"{v:6.3f}" for v in row) + f"   {np.mean(row):.3f}")
    pooled = res["base"]["pooled"]
    out.append("    pooled  " + "  ".join(f"{pooled[t]:6.3f}" for t in TARGETS) + f"   {np.mean(list(pooled.values())):.3f}")
    out += ["", "[2] Subgroups, pooled leave-one-cycle-out predictions: AUROC [95% CI] | mean predicted vs observed"]
    for r in res["subgroups"]:
        if "skipped" in r:
            out.append(f"    {r['family']:10s}{r['level']:20s} n={r['n']:5d}  skipped ({r['skipped']})")
            continue
        cells = []
        for t in TARGETS:
            c = r[t]
            auc = f"{c['auroc']:.3f} [{c['ci95'][0]:.3f},{c['ci95'][1]:.3f}]" if "auroc" in c else "   (too few events)  "
            cells.append(f"{auc} {c['mean_predicted']:.2f}/{c['observed']:.2f}")
        out.append(f"    {r['family']:10s}{r['level']:20s} n={r['n']:5d}  " + " | ".join(cells))
    out += ["", "[3] Label certainty ('no' with nothing measured to contradict it). Indicative only: removing those rows also changes who the negatives are"]
    for t, v in res["label_certainty"].items():
        share = ", ".join(f"{c} {s:.1%}" for c, s in v["unmeasured_negative_share_by_cycle"].items())
        compare_line = (f"      AUROC all rows {v['auroc_all_rows']:.3f} (n={v['n_all']:,}) vs without those rows "
                        f"{v['auroc_without_unmeasured_negatives']:.3f} (n={v['n_without']:,})")
        out += [f"    {LABEL[t]}: unmeasured-negative share by cycle: {share}", compare_line]
    out += ["", "[4] Learning curve (train on a share of cycles D-H, score cycle I)"]
    out.append("    share  n_train  " + "  ".join(f"{LABEL[t][:5]:>6s}" for t in TARGETS))
    out += [f"    {k:5s}  {v['n_train']:7,d}  " + "  ".join(f"{v[t]:6.3f}" for t in TARGETS) for k, v in res["learning_curve"].items()]
    out += ["", "[5] Candidate improvements (adopt = better in all 6 cycles AND paired 95% interval excludes zero)"]
    for name, cmp_ in res["candidates"].items():
        out.append(f"    {name}")
        m = cmp_["macro"]
        out.append(f"      macro      {fmt_ci(m)}  -> {'ADOPT' if m['adopt'] else 'not adopted'}")
        out += [f"      {LABEL[t]:13s}{fmt_ci(h)}  -> {'ADOPT' if h['adopt'] else 'not adopted'}" for t, h in cmp_["per_head"].items()]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=500)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"base_analysis_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    boot = 20 if args.quick else args.boot
    shared = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    if args.quick:
        shared["n_estimators"] = 30
    base_params = {t: dict(shared) for t in TARGETS}
    df = load_training(args.quick)
    t0 = time.time()
    print(f"adults in cycles D-I: {len(df):,}", flush=True)

    base = loco_predict(df, FULL, base_params)
    print(f"  base done ({time.time() - t0:.0f}s)", flush=True)
    yv = df[list(TARGETS)].to_numpy(int)
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(df), len(df)) for _ in range(boot)]
    base_boot = boot_aucs(yv, base.to_numpy(), draws)
    per_cycle = cycle_aucs(df, base)
    res: dict[str, Any] = {
        "base": {"per_cycle": {c: [float(x) for x in r] for c, r in zip(TRAIN, per_cycle, strict=True)},
                 "pooled": {t: float(roc_auc_score(yv[:, j], base.iloc[:, j])) for j, t in enumerate(TARGETS)}},
        "subgroups": subgroup_table(df, base, 20 if args.quick else 200),
        "label_certainty": label_certainty(df, base),
        "learning_curve": learning_curve(df, base_params, [0.5, 1.0] if args.quick else [0.2, 0.4, 0.6, 0.8, 1.0], 1 if args.quick else 3),
        "candidates": {},
    }
    print(f"  diagnostics done ({time.time() - t0:.0f}s)", flush=True)

    res["candidates"]["a) derived clinical features (+6 inputs)"] = compare(df, base, loco_predict(df, FULL + DERIVED, base_params), draws, base_boot)
    print(f"  candidate a done ({time.time() - t0:.0f}s)", flush=True)
    seeds = tuple(SEED + i for i in range(2 if args.quick else 5))
    res["candidates"][f"b) average of {len(seeds)} XGBoost seeds"] = compare(df, base, loco_predict(df, FULL, base_params, seeds), draws, base_boot)
    print(f"  candidate b done ({time.time() - t0:.0f}s)", flush=True)
    for name, depth in CAPACITY.items():
        params = {t: {**shared, "max_depth": depth, "n_estimators": max(10, round(shared["n_estimators"] * 6 / depth))} for t in TARGETS}
        res["candidates"][f"c) capacity {name} (trees x {6 / depth:.2f})"] = compare(df, base, loco_predict(df, FULL, params), draws, base_boot)
        print(f"  candidate c {name} done ({time.time() - t0:.0f}s)", flush=True)

    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    lines = ["=== PASTE FROM HERE ===", f"base-model analysis, cycles D-I only | {env}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    lines += [*show(res), "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(), "quick_mode": args.quick, "bootstrap_resamples": boot, "results": res}, indent=1))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
