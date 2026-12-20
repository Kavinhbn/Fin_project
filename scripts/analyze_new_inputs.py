r"""Is there NEW information to add? Eight candidate input groups the model does not use yet, tested on the TRAINING cycles D-I only.

Cycles J (2017-18) and L (2021-23) are never read, so nothing here can be chosen by looking at them. Leave-one-cycle-out: each cycle is
predicted by a model trained on the other five (same design and models as scripts/analyze_base_model.py: one XGBoost per disease, strict
mode, hyper-parameters of reports/best_params.json). The base is the 27 inputs of the shipped model; a candidate group is added to it.

ONE adoption rule, fixed in advance and applied to each group (macro AUROC over the three diseases):
  1 the group is recorded for at least half of the adults in at least 4 of the 6 cycles (otherwise it cannot be a dependable input);
  2 macro AUROC is better in EVERY held-out cycle in which the group is recorded for at least half of the adults;
  3 the paired 95% bootstrap interval of the pooled macro difference excludes zero;
  4 the pooled macro gain is at least +0.003 (the smallest gain worth an extra field on the form; 5-seed averaging gave +0.0005).
Nothing else is adopted, whatever its point estimate. Eight groups are tested, so one passing by luck is not impossible; condition 2 alone
has a 1-in-64 chance per group under no effect, and the other three conditions must hold as well.

How the candidates were chosen (disclosed): by the analyst, from plausibility and from being in the public NHANES files for every training
cycle. Left out ON PRINCIPLE: anything a doctor told the person (diagnoses, "told high cholesterol"), medicines, health-care use and
insurance, because they record that the disease was diagnosed, which is what the labels already contain. Left out because the files do not
cover the cycles: snoring (asked in 3 of 6 cycles), insulin and apolipoprotein B (fasting third only). Waist and height were tried before
and added about nothing.

Caveats that go with any gain: self-rated health, depression score and cotinine partly reflect disease already present, like creatinine did,
so a gain would improve detection of CURRENT status, not prediction of future disease. The dietary recall is one day of reporting. A
self-rating of health may mostly record that a diagnosis is already known, which is no use for finding people who do NOT know; part 4 of
the report therefore shows the gain separately for undiagnosed and already-diagnosed cases (descriptive: it is not an adoption condition,
because it was added after a test run on a 4,000-adult sample suggested health ratings would pass, and the rule is not changed after seeing numbers).

Colab:  !git clone --depth 1 https://github.com/Kavinhbn/Fin_project && python Fin_project/scripts/analyze_new_inputs.py
It downloads the public CDC files for cycles D-I and prints a block between PASTE FROM HERE / PASTE TO HERE. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import http.client
import json
import logging
import platform
import subprocess
import sys
import time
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
from analyze_base_model import (
    FULL,
    LABEL,
    RAW,
    TRAIN,
    boot_aucs,
    compare,
    load_training,
    loco_predict,
)
from evaluate_untouched_cycle import ci95, ensure_files
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import features, nhanes

YEARS = {letter: int(span.split("-")[0]) for letter, span in nhanes.CYCLES.items()}
MIN_SHARE, MIN_CYCLES, MIN_GAIN = 0.5, 4, 0.003

# Which CDC file holds each extra component in each cycle (the file name changes, and CDC published no CRP file for 2011-2014).
STEMS: dict[str, dict[str, str]] = {
    "SLQ": dict.fromkeys(TRAIN, "SLQ"),
    "COT": {"D": "COT", "E": "COTNAL", "F": "COTNAL", "G": "COTNAL", "H": "COT", "I": "COT"},
    "DR1TOT": dict.fromkeys(TRAIN, "DR1TOT"),
    "DPQ": dict.fromkeys(TRAIN, "DPQ"),
    "HUQ": dict.fromkeys(TRAIN, "HUQ"),
    "CRP": {"D": "CRP", "E": "CRP", "F": "CRP", "I": "HSCRP"},
    "PBCD": dict.fromkeys(TRAIN, "PbCd"),
}
DPQ_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]
DIET_RAW = ["DR1DRSTZ", "DR1TKCAL", "DR1TSODI", "DR1TPOTA", "DR1TSUGR", "DR1TFIBE", "DR1TSFAT"]
KEEP: dict[str, list[str]] = {
    "SLQ": ["SLD010H", "SLD012"], "COT": ["LBXCOT"], "DR1TOT": DIET_RAW, "DPQ": DPQ_ITEMS, "HUQ": ["HUQ010"],
    "CRP": ["LBXCRP", "LBXHSCRP"], "PBCD": ["LBXBPB", "LBXBCD"],
}
PAQ_RAW = ["PAD680", "PAQ650", "PAQ665", "PAQ635"]  # cycle D used an older physical-activity questionnaire without them: NaN there
RAW_NEEDED = sorted({c for cols in KEEP.values() for c in cols} | set(PAQ_RAW))

# name -> (columns added to the model, how the information would be collected)
GROUPS: dict[str, tuple[list[str], str]] = {
    "sleep hours": (["SLEEP_HOURS"], "one question"),
    "physical activity and sitting": (["SEDENTARY_MIN", "VIGOROUS_REC", "MODERATE_REC", "WALK_OR_BIKE"], "four questions"),
    "tobacco smoke exposure (serum cotinine)": (["COTININE"], "blood test, not routine"),
    "blood lead and cadmium": (["LEAD", "CADMIUM"], "blood test, not routine"),
    "inflammation (C-reactive protein)": (["CRP_MG_L"], "blood test, fairly common"),
    "mood (PHQ-9 depression score)": (["PHQ9"], "nine-question form"),
    "self-rated general health": (["GENERAL_HEALTH"], "one question"),
    "diet (one 24-hour recall)": (["DIET_KCAL", "DIET_SODIUM", "DIET_POTASSIUM", "DIET_SUGAR", "DIET_FIBRE", "DIET_SAT_FAT"],
                                  "24-hour recall interview, heavy"),
}
CANDIDATE_COLUMNS = [c for cols, _ in GROUPS.values() for c in cols]


# ------------------------------------------------------------------------------------------------ data
def derive_candidates(raw: pd.DataFrame) -> pd.DataFrame:
    """Model-ready candidate columns from the raw NHANES variables (NHANES codes for refused / don't know become missing)."""
    out = pd.DataFrame(index=raw.index)
    sleep = raw["SLD010H"].fillna(raw["SLD012"])  # hours; the question changed name in 2015-16
    out["SLEEP_HOURS"] = sleep.where(sleep.between(1, 14))
    out["SEDENTARY_MIN"] = raw["PAD680"].where(raw["PAD680"].between(0, 1440))
    for name, col in (("VIGOROUS_REC", "PAQ650"), ("MODERATE_REC", "PAQ665"), ("WALK_OR_BIKE", "PAQ635")):
        out[name] = raw[col].map({1: 1.0, 2: 0.0})
    out["COTININE"] = raw["LBXCOT"]
    out["LEAD"], out["CADMIUM"] = raw["LBXBPB"], raw["LBXBCD"]
    out["CRP_MG_L"] = (raw["LBXCRP"] * 10).fillna(raw["LBXHSCRP"])  # 2005-2010 files report mg/dL, 2015-16 reports mg/L
    items = raw[DPQ_ITEMS]
    out["PHQ9"] = items.sum(axis=1).where(items.apply(lambda s: s.between(0, 3)).all(axis=1))  # only when all nine were answered
    out["GENERAL_HEALTH"] = raw["HUQ010"].where(raw["HUQ010"].between(1, 5))  # 1 excellent ... 5 poor
    reliable = raw["DR1DRSTZ"] == 1  # NCHS flag: the day-1 recall is complete and reliable
    for name, col in (("DIET_KCAL", "DR1TKCAL"), ("DIET_SODIUM", "DR1TSODI"), ("DIET_POTASSIUM", "DR1TPOTA"),
                      ("DIET_SUGAR", "DR1TSUGR"), ("DIET_FIBRE", "DR1TFIBE"), ("DIET_SAT_FAT", "DR1TSFAT")):
        out[name] = raw[col].where(reliable)
    return out


def download_with_retries(items: list[tuple[str, str, int]], raw_dir: Path, rounds: int = 5) -> None:
    """`ensure_files` skips files already on disk, so repeating it resumes. It does not retry a connection that drops in the middle of a
    large file (http.client.IncompleteRead), which the 12 MB dietary files can do, so that case is retried here."""
    for attempt in range(1, rounds + 1):
        try:
            ensure_files(items, raw_dir)
            return
        except (http.client.HTTPException, OSError, SystemExit) as err:
            print(f"  download round {attempt} of {rounds} incomplete ({type(err).__name__}); retrying", flush=True)
            time.sleep(3 * attempt)
    raise SystemExit("CDC downloads kept failing - run again in a few minutes")


def load_extra(raw_dir: Path) -> pd.DataFrame:
    """One row per participant (SEQN) with the raw extra variables for cycles D-I."""
    download_with_retries([(stem, letter, YEARS[letter]) for by_cycle in STEMS.values() for letter, stem in by_cycle.items()], raw_dir)
    frames = []
    for letter in TRAIN:
        merged: pd.DataFrame | None = None
        parts = [(by_cycle[letter], KEEP[comp]) for comp, by_cycle in STEMS.items() if letter in by_cycle] + [("PAQ", PAQ_RAW)]
        for stem, cols in parts:
            table = pd.read_sas(raw_dir / f"{stem}_{letter}.xpt", format="xport")
            table = table[["SEQN", *[c for c in cols if c in table.columns]]].drop_duplicates("SEQN")
            merged = table if merged is None else merged.merge(table, on="SEQN", how="outer")
        assert merged is not None
        frames.append(merged)
    extra = pd.concat(frames, ignore_index=True).drop_duplicates("SEQN")
    for col in RAW_NEEDED:
        if col not in extra:
            extra[col] = np.nan
    return extra


def build(quick: bool) -> pd.DataFrame:
    df = load_training(quick)
    extra = load_extra(RAW)
    df = df.merge(extra, on="SEQN", how="left")
    return pd.concat([df, derive_candidates(df)], axis=1)


def check_no_label_defining_columns() -> None:
    banned = set(features.NEVER_FEATURES) | set(features.GLUCOSE_FEATURES) | set(features.BP_FEATURES)
    assert not banned & set(CANDIDATE_COLUMNS), "a candidate column defines a label"
    assert not set(FULL) & set(CANDIDATE_COLUMNS), "a candidate is already an input"


# ------------------------------------------------------------------------------------------------ analysis
def availability(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Share of adults with the group's first column recorded, per cycle."""
    return {name: {c: float(df.loc[df["CYCLE"] == c, cols[0]].notna().mean()) for c in TRAIN} for name, (cols, _) in GROUPS.items()}


def eligible_cycles(share: dict[str, float]) -> list[str]:
    return [c for c in TRAIN if share[c] >= MIN_SHARE]


def decide(res: dict[str, Any], eligible: list[str]) -> dict[str, Any]:
    """The adoption rule at the top of this file."""
    gain = {c: float(np.mean(res["per_cycle_gain"][c])) for c in TRAIN}
    better = [c for c in eligible if gain[c] > 0]
    checks = {
        f"recorded for half the adults in at least {MIN_CYCLES} cycles": len(eligible) >= MIN_CYCLES,
        "better in every cycle where it is recorded": bool(eligible) and len(better) == len(eligible),
        "paired 95% interval excludes zero": bool(res["macro"]["ci95"][0] > 0),
        f"macro gain at least +{MIN_GAIN}": bool(res["macro"]["difference"] >= MIN_GAIN),
    }
    return {"eligible_cycles": eligible, "cycles_better": better, "checks": checks, "adopt": all(checks.values())}


def gain_where_present(df: pd.DataFrame, base: pd.DataFrame, cand: pd.DataFrame, present: np.ndarray, boot: int) -> dict[str, Any]:
    """Descriptive only: the same comparison restricted to adults who HAVE the input (what it adds when it is provided)."""
    rows = np.flatnonzero(present)
    yv = df[list(TARGETS)].to_numpy(int)[rows]
    pb, pc = base.to_numpy()[rows], cand.to_numpy()[rows]
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(rows), len(rows)) for _ in range(boot)]
    diff_boot = boot_aucs(yv, pc, draws) - boot_aucs(yv, pb, draws)
    point = [roc_auc_score(yv[:, j], pc[:, j]) - roc_auc_score(yv[:, j], pb[:, j]) for j in range(len(TARGETS))]
    return {"n_adults": len(rows), "macro_difference": float(np.mean(point)), "macro_ci95": ci95(diff_boot.mean(axis=0)),
            "per_head": {t: float(point[j]) for j, t in enumerate(TARGETS)}}


def told_by_doctor(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Adults who already know they have the disease (same definition as scripts/analyze_screening_reliability.py)."""
    return {"diabetes": (df["DIQ010"] == 1) | (df["DIQ050"] == 1) | (df["DIQ070"] == 1),
            "hypertension": (df["BPQ020"] == 1) | (df["BPQ040A"] == 1)}


def gain_by_awareness(df: pd.DataFrame, base: pd.DataFrame, cand: pd.DataFrame, boot: int) -> dict[str, Any]:
    """Descriptive only: does the added input help find people who do NOT know they are ill, or only people already diagnosed?
    AUROC of the cases in each group against healthy adults, with and without the input. An input that records that the disease is
    already known (a self-rating of health can) would help the second group and not the first, which is useless for screening."""
    rng = np.random.default_rng(SEED)
    res: dict[str, Any] = {}
    for t, known in told_by_doctor(df).items():
        case = df[t].astype(int).eq(1)
        res[t] = {}
        for name, group in (("undiagnosed", case & ~known), ("already diagnosed", case & known)):
            mask = (~case | group).to_numpy()
            y = group.to_numpy()[mask].astype(int)
            pb, pc = base[t].to_numpy()[mask], cand[t].to_numpy()[mask]
            draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
            diffs = [roc_auc_score(y[d], pc[d]) - roc_auc_score(y[d], pb[d]) for d in draws if 0 < y[d].sum() < len(d)]
            res[t][name] = {"n_cases": int(y.sum()), "auroc_without": float(roc_auc_score(y, pb)), "auroc_with": float(roc_auc_score(y, pc)),
                            "difference": float(roc_auc_score(y, pc) - roc_auc_score(y, pb)), "ci95": ci95(np.array(diffs))}
    return res


# ------------------------------------------------------------------------------------------------ report
def show(res: dict[str, Any]) -> list[str]:
    out = [f"[1] How much of the adult sample has each input recorded, by cycle ({', '.join(TRAIN)}), and how it would be collected"]
    for name, share in res["availability"].items():
        out.append(f"    {name:42s}" + " ".join(f"{share[c]:4.0%}" for c in TRAIN) + f"   {GROUPS[name][1]}")
    out += ["", "[2] Gain in macro AUROC when the group is ADDED to the 27 inputs (leave-one-cycle-out, strict mode)",
            f"    rule: every cycle where recorded + interval above zero + gain of at least +{MIN_GAIN} + recorded in {MIN_CYCLES}+ cycles"]
    for name, r in res["groups"].items():
        m = r["compare"]["macro"]
        d = r["decision"]
        out.append(f"    {name}")
        out.append(f"      macro {m['difference']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]  better in {len(d['cycles_better'])} of "
                   f"{len(d['eligible_cycles'])} cycles where recorded   -> {'ADOPT' if d['adopt'] else 'not adopted'}")
        heads = r["compare"]["per_head"]
        out.append("      per disease  " + "   ".join(f"{LABEL[t]} {heads[t]['difference']:+.4f} [{heads[t]['ci95'][0]:+.4f}, {heads[t]['ci95'][1]:+.4f}]"
                                                    for t in TARGETS))
        out += [f"      [{'pass' if ok else 'FAIL'}] {check}" for check, ok in d["checks"].items() if not ok]
    out += ["", "[3] The same comparison only among adults who HAVE the input (descriptive: what it adds when it is provided)"]
    for name, r in res["groups"].items():
        p = r["where_present"]
        out.append(f"    {name:42s} n={p['n_adults']:6,d}  macro {p['macro_difference']:+.4f} [{p['macro_ci95'][0]:+.4f}, {p['macro_ci95'][1]:+.4f}]")
    out += ["", "[4] Does it help find adults who do NOT yet know they are ill? Change in AUROC (cases vs healthy adults), by what the cases were told",
            "    (descriptive, not part of the adoption rule; a gain only among 'already diagnosed' would be no use for screening)"]
    for name, r in res["groups"].items():
        out.append(f"    {name}")
        for t, groups in r["by_awareness"].items():
            cells = [f"{who} {groups[who]['difference']:+.4f} [{groups[who]['ci95'][0]:+.4f}, {groups[who]['ci95'][1]:+.4f}]"
                     for who in ("undiagnosed", "already diagnosed")]
            out.append(f"      {LABEL[t]:13s}" + "   ".join(cells))
    allm = res["all_together"]["compare"]["macro"]
    out += ["", "[5] All eight groups together (reference for the ceiling of this idea; not an adoption candidate)",
            f"    macro {allm['difference']:+.4f} [{allm['ci95'][0]:+.4f}, {allm['ci95'][1]:+.4f}]"]
    adopted = res["adopted"]
    out += ["", f"[6] Adopted by the rule: {', '.join(adopted) if adopted else 'none'}"]
    if "adopted_together" in res:
        m = res["adopted_together"]["compare"]["macro"]
        out.append(f"    adopted groups together: macro {m['difference']:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--boot", type=int, default=300)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"new_inputs_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    logging.disable(logging.WARNING)
    set_global_seed()
    check_no_label_defining_columns()
    boot = 20 if args.quick else args.boot
    shared = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    if args.quick:
        shared["n_estimators"] = 30
    params = {t: dict(shared) for t in TARGETS}
    df = build(args.quick)
    print(f"adults in cycles D-I: {len(df):,}", flush=True)
    t0 = time.time()
    base = loco_predict(df, FULL, params)
    print(f"  base done ({time.time() - t0:.0f}s)", flush=True)
    yv = df[list(TARGETS)].to_numpy(int)
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(df), len(df)) for _ in range(boot)]
    base_boot = boot_aucs(yv, base.to_numpy(), draws)
    share = availability(df)
    res: dict[str, Any] = {"availability": share, "groups": {}}
    for name, (cols, how) in GROUPS.items():
        cand = loco_predict(df, FULL + cols, params)
        cmp_ = compare(df, base, cand, draws, base_boot)
        res["groups"][name] = {"columns": cols, "how_collected": how, "compare": cmp_, "decision": decide(cmp_, eligible_cycles(share[name])),
                               "where_present": gain_where_present(df, base, cand, df[cols[0]].notna().to_numpy(), boot),
                               "by_awareness": gain_by_awareness(df, base, cand, boot)}
        print(f"  {name} done ({time.time() - t0:.0f}s)", flush=True)
    everything = loco_predict(df, FULL + CANDIDATE_COLUMNS, params)
    res["all_together"] = {"compare": compare(df, base, everything, draws, base_boot)}
    res["adopted"] = [n for n, r in res["groups"].items() if r["decision"]["adopt"]]
    if len(res["adopted"]) >= 2:
        cols = [c for n in res["adopted"] for c in GROUPS[n][0]]
        res["adopted_together"] = {"compare": compare(df, base, loco_predict(df, FULL + cols, params), draws, base_boot)}
    print(f"  all done ({time.time() - t0:.0f}s)", flush=True)

    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    lines = ["=== PASTE FROM HERE ===", f"new-input search, cycles D-I only | {env}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    lines += [*show(res), "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(), "quick_mode": args.quick, "bootstrap_resamples": boot, "results": res}, indent=1))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
