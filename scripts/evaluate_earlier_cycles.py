r"""Score the frozen pipeline ONCE on the three EARLIER NHANES cycles A-C (1999-2004), never used for training or any decision.

Plan: paper/PROTOCOL_EARLIER_CYCLES_1999_2004.md (commit and push it BEFORE running this on cycles A-C).
Models are trained on cycles D-I (2005-2016) only, exactly like the shipped bundles, with the hyper-parameters of reports/best_params.json.
Nothing is tuned, selected or adjusted using cycles A-C. Cycle J is scored with the same code as a reference. This is a test of whether the
claims hold in an EARLIER era of the same survey, not a forecast: the models are trained on later years than they are scored on.

It re-uses the frozen scoring code of scripts/evaluate_untouched_cycle.py (cycle L protocol) so both tests are scored identically.

  --target ABC   score A, B, C separately and pooled (and J as the reference).
  --target J     dry run: cycles A-C are not downloaded and never read (tests the code path).
  --check-data-only   build the A-C data and print label-free checks (counts, missing share, medians, label prevalence); no models.

Colab:  !git clone --depth 1 https://github.com/Kavinhbn/Fin_project && python Fin_project/scripts/evaluate_earlier_cycles.py
It downloads the public CDC files and prints a block between PASTE FROM HERE / PASTE TO HERE. Expect about an hour on the free CPU.
Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import http.client
import json
import logging
import platform
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc

ROOT = euc.ROOT
import numpy as np
import pandas as pd
import sklearn
import xgboost

from common.config import TARGETS, set_global_seed
from data_preprocessing import nhanes
from data_preprocessing.labels import build_labels

RAW_EARLY = ROOT / "data" / "raw_1999"
EARLY_YEARS = {"A": 1999, "B": 2001, "C": 2003}          # first year of the cycle = CDC folder
# component -> CDC file stem per cycle. HDL is in the cholesterol file in these cycles, so "HDL" reads the "TCHOL" file.
STEMS: dict[str, dict[str, str]] = {
    "DEMO": {"A": "DEMO", "B": "DEMO_B", "C": "DEMO_C"}, "BMX": {"A": "BMX", "B": "BMX_B", "C": "BMX_C"},
    "BPX": {"A": "BPX", "B": "BPX_B", "C": "BPX_C"}, "GHB": {"A": "LAB10", "B": "L10_B", "C": "L10_C"},
    "GLU": {"A": "LAB10AM", "B": "L10AM_B", "C": "L10AM_C"}, "TCHOL": {"A": "LAB13", "B": "L13_B", "C": "L13_C"},
    "TRIGLY": {"A": "LAB13AM", "B": "L13AM_B", "C": "L13AM_C"}, "BIOPRO": {"A": "LAB18", "B": "L40_B", "C": "L40_C"},
    "CBC": {"A": "LAB25", "B": "L25_B", "C": "L25_C"}, "ALB_CR": {"A": "LAB16", "B": "L16_B", "C": "L16_C"},
    "DIQ": {"A": "DIQ", "B": "DIQ_B", "C": "DIQ_C"}, "BPQ": {"A": "BPQ", "B": "BPQ_B", "C": "BPQ_C"},
    "MCQ": {"A": "MCQ", "B": "MCQ_B", "C": "MCQ_C"}, "SMQ": {"A": "SMQ", "B": "SMQ_B", "C": "SMQ_C"},
    "PAQ": {"A": "PAQ", "B": "PAQ_B", "C": "PAQ_C"},
}
# variables whose NAME differs between cycles; value = (name in the file, name used by the pipeline). Same quantity, same unit.
RENAMES: dict[tuple[str, str], tuple[str, str]] = {
    ("TCHOL", "A"): ("LBDHDL", "LBDHDD"), ("TCHOL", "B"): ("LBDHDL", "LBDHDD"), ("TCHOL", "C"): ("LBXHDD", "LBDHDD"),
    ("BIOPRO", "B"): ("LBDSCR", "LBXSCR"),
}
# CDC, NHANES 1999-2000 Standard Biochemistry Profile (LAB18), Analytic Notes: "Correction for Serum Creatinine for NHANES 1999-2000 is
# highly recommended: Standard Creatinine (Y) = 1.013*NHANES Creatinine (X) + 0.147". Applied to cycle A only. For 2001-2002 and 2003-2004
# CDC's pages say no correction is necessary.
CREATININE_CORRECTION_A = (1.013, 0.147)
WEIGHT_COLS = euc.WEIGHT_COLS

# Inputs the three early cycles do not carry at all (family history first asked in 2005; PAQ605 first asked in 2005)
NO_LONGER_ASKED = euc.NO_LONGER_ASKED
# Inputs whose measurement CDC documents as different before 2005: HDL (heparin-Mn precipitation for most 1999-2002 samples, direct
# immunoassay from 2003, a different lab again from 2005; CDC "cautions" about HDL trends for 1999-2008) and creatinine (Jaffe; correction
# recommended for 1999-2000, applied above). HbA1c also changed instrument (Primus CLC330 in 1999-2004, Tosoh from 2005, cross-over regression
# withdrawn by CDC) but it is not one of the 27 inputs: it enters the models only through the label-defining measurements that each head
# may or may not see, so it cannot be dropped by an input list. Its median shift is printed by the data check instead.
MEASUREMENT_CHANGED = ["LBDHDD", "LBXSCR"]
V1 = euc.V1
V2 = [c for c in V1 if c not in MEASUREMENT_CHANGED]


def configure_scoring() -> None:
    """Re-use the cycle-L scoring code with this protocol's V2 (measurement-changed inputs removed instead of TG/LDL/pulse)."""
    euc.MODELS["cascade V2"] = (V2, "cascade")
    euc.PAIR_MEANING[("cascade V1", "cascade V2")] = "value of HDL and creatinine (V1 minus V2)"


# ------------------------------------------------------------------------------------------------ data
def download_early(raw: Path = RAW_EARLY, rounds: int = 6) -> None:
    """CDC files for cycles A-C. Written to a .part file and renamed, so an interrupted download is never mistaken for a finished one."""
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [(comp, letter, stem) for comp, by in STEMS.items() for letter, stem in by.items()]
    for attempt in range(1, rounds + 1):
        todo = [(c, letter, s) for c, letter, s in jobs if not (raw / f"{c}_{letter}.xpt").exists()]
        if not todo:
            return
        print(f"downloading {len(todo)} CDC files for cycles A-C into {raw.name} (round {attempt}) ...", flush=True)
        for comp, letter, stem in todo:
            url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{EARLY_YEARS[letter]}/DataFiles/{stem}.xpt"
            part = raw / f"{comp}_{letter}.xpt.part"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
                    part.write_bytes(r.read())
                part.rename(raw / f"{comp}_{letter}.xpt")
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException):
                part.unlink(missing_ok=True)
                time.sleep(2 * attempt)
    raise SystemExit("CDC downloads kept failing - run again in a few minutes")


def correct_creatinine_1999(df: pd.DataFrame) -> pd.DataFrame:
    """CDC's recommended correction for cycle A only; the input is not modified."""
    out = df.copy()
    slope, intercept = CREATININE_CORRECTION_A
    in_a = out["CYCLE"] == "A"
    out.loc[in_a, "LBXSCR"] = slope * out.loc[in_a, "LBXSCR"] + intercept
    return out


def load_early_cycle(letter: str, raw: Path = RAW_EARLY) -> pd.DataFrame:
    """One early cycle in the column layout of nhanes.load_cycle (left join from DEMO), plus the survey-design columns."""
    merged: pd.DataFrame | None = None
    for comp, cols in nhanes.COMPONENTS.items():
        file_comp = "TCHOL" if comp == "HDL" else comp                     # HDL lives in the cholesterol file
        table = pd.read_sas(raw / f"{file_comp}_{letter}.xpt", format="xport").drop_duplicates("SEQN")
        if (file_comp, letter) in RENAMES:
            old, new = RENAMES[(file_comp, letter)]
            table = table.rename(columns={old: new})
        want = [*cols, *[c for c in WEIGHT_COLS if comp == "DEMO" and c not in cols]]
        for absent in [c for c in want if c not in table.columns]:
            table[absent] = np.nan                                            # asked in no early cycle: stays missing, never replaced
        table = table[want]
        merged = table if merged is None else merged.merge(table, on="SEQN", how="left")
    assert merged is not None
    merged["CYCLE"] = letter
    return merged


def build_early_dataset(raw: Path = RAW_EARLY) -> pd.DataFrame:
    """Adults of cycles A-C with the paper's labels, the cycle-A creatinine correction, and the usual recoding."""
    frames = [load_early_cycle(letter, raw) for letter in EARLY_YEARS]
    df = correct_creatinine_1999(pd.concat(frames, ignore_index=True))
    # NHANES numbers its variance strata afresh in each cycle; make them unique so the pooled Rao-Wu bootstrap never merges two cycles' strata
    df["SDMVSTRA"] = df["SDMVSTRA"] + 100 * df["CYCLE"].map({letter: k for k, letter in enumerate(EARLY_YEARS)})
    df = df[df["RIDAGEYR"] >= nhanes.MIN_AGE].reset_index(drop=True)
    return nhanes.recode(build_labels(df))


def schema_problems(early: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Anything that would make the fitted models fail on the early cycles, found before an hour of training is spent."""
    needed = [*euc.FULL, *TARGETS, *WEIGHT_COLS, "BPQ040A", "BPQ020", "BMXBMI", "LBXGH", "LBXGLU", "SBP_MEAN", "CYCLE"]
    problems = [f"missing column {c}" for c in needed if c not in early.columns]
    for c in euc.FULL:
        if c in early.columns and c in reference.columns and early[c].dtype != reference[c].dtype:
            problems.append(f"{c}: dtype {early[c].dtype} here, {reference[c].dtype} in the training data")
    return problems


def check_data(early: pd.DataFrame, reference: pd.DataFrame) -> list[str]:
    """Label-free checks (counts, missing shares, medians) plus label prevalence; no model has been scored."""
    train, j = reference[reference["CYCLE"] != "J"], reference[reference["CYCLE"] == "J"]
    out = ["[data] checks before any model is scored", ""]
    out.append("adults 20+ with all three labels: " + ", ".join(f"{c} {int((early['CYCLE'] == c).sum()):,}" for c in EARLY_YEARS)
               + f" | pooled {len(early):,} | D-I {len(train):,} | J {len(j):,}")
    out.append("label prevalence (unweighted), " + "; ".join(
        f"{c}: " + " ".join(f"{euc.LABEL[t][:4]} {early.loc[early['CYCLE'] == c, t].mean():.1%}" for t in TARGETS) for c in EARLY_YEARS)
        + "; J: " + " ".join(f"{euc.LABEL[t][:4]} {j[t].mean():.1%}" for t in TARGETS))
    rows = {}
    for c in euc.FULL:
        row = {f"miss {k}": early.loc[early["CYCLE"] == k, c].isna().mean() for k in EARLY_YEARS}
        row.update({"miss D-I": train[c].isna().mean(), "miss J": j[c].isna().mean()})
        row.update({f"med {k}": early.loc[early["CYCLE"] == k, c].median() for k in EARLY_YEARS})
        row.update({"med D": train.loc[train["CYCLE"] == "D", c].median(), "med I": train.loc[train["CYCLE"] == "I", c].median(),
                    "med J": j[c].median()})
        rows[c] = row
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    out += ["", "share missing and median per input (cycle A creatinine is after the CDC correction)", pd.DataFrame(rows).T.round(3).to_string()]
    glyc = {c: (early[c].median(), train[c].median(), j[c].median()) for c in ("LBXGH", "LBXGLU", "SBP_MEAN", "DBP_MEAN")}
    out += ["", "label-defining measurements, median A-C | D-I | J: " + "; ".join(
        f"{c} {a:.2f} | {b:.2f} | {d:.2f}" for c, (a, b, d) in glyc.items())]
    gone = [c for c in euc.FULL if early[c].isna().all()]
    out += ["", f"inputs entirely missing in A-C: {gone}", f"V1 = {len(V1)} inputs, V2 = {len(V2)} (V1 without {MEASUREMENT_CHANGED})",
            f"schema problems: {schema_problems(early, reference) or 'none'}"]
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["ABC", "J"], default="ABC", help="J = dry run; cycles A-C are not read at all")
    parser.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for the pooled A-C result and for J")
    parser.add_argument("--boot-each", type=int, default=300, help="bootstrap resamples for each single early cycle")
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--check-data-only", action="store_true")
    parser.add_argument("--raw-early", type=Path, default=RAW_EARLY)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out_path = args.out or ROOT / "reports" / f"earlier_cycles_{args.target}_{started:%Y%m%d_%H%M%S}.json"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite (pass a new --out)")
    boot, boot_each = (20, 20) if args.quick else (args.boot, args.boot_each)
    logging.disable(logging.WARNING)
    set_global_seed()
    configure_scoring()
    euc.ensure_files([(c, letter, int(years.split("-")[0])) for letter, years in nhanes.CYCLES.items() for c in nhanes.COMPONENTS], euc.RAW)
    reference = euc.build_reference_dataset()
    early = None
    if args.target == "ABC":
        download_early(args.raw_early)
        early = build_early_dataset(args.raw_early)
    train = reference[reference["CYCLE"] != "J"].reset_index(drop=True)
    j = reference[reference["CYCLE"] == "J"].reset_index(drop=True)
    env = (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
           f"scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}")
    header = ["=== PASTE FROM HERE ===", f"target: {args.target} | environment: {env}"]
    if args.quick:
        header.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    if early is not None and (problems := schema_problems(early, reference)):
        raise SystemExit(f"cycles A-C do not match the training data layout: {problems}")
    if args.check_data_only:
        if early is None:
            raise SystemExit("--check-data-only needs --target ABC")
        print("\n".join([*header, *check_data(early, reference), "=== PASTE TO HERE ==="]))
        return
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    ytr = train[list(TARGETS)].astype(int)
    print(f"training on cycles {sorted(train['CYCLE'].unique())} ({len(train):,} adults) ...", flush=True)
    fitted = euc.fit_models(train, ytr, params)
    frames: list[tuple[str, pd.DataFrame, int]] = [("J", j, boot)]
    if early is not None:
        frames = [("A-C", early.reset_index(drop=True), boot), *[(c, early[early["CYCLE"] == c].reset_index(drop=True), boot_each)
                                                                  for c in EARLY_YEARS], *frames]
    results = {name: euc.evaluate_cycle(name, frame, train, ytr, fitted, b) for name, frame, b in frames}
    notes = [(f"inputs: V1 = {len(V1)} (production minus the 3 never asked before 2005), V2 = {len(V2)}, "
              f"ORIGINAL = {len(euc.ORIGINAL)}, FULL = {len(euc.FULL)}"),
             "training cycles D-I only; hyper-parameters reports/best_params.json; protocol paper/PROTOCOL_EARLIER_CYCLES_1999_2004.md"]
    lines = [*header, *notes, ""]
    for name, _, _ in frames:
        lines += [*euc.show(results[name]), ""]
    lines.append("=== PASTE TO HERE ===")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "target": args.target,
                                    "bootstrap_resamples": boot, "bootstrap_resamples_single_cycle": boot_each, "results": results}, indent=1))
    print("\n".join(lines))
    print(f"\n(full details written to {out_path})")


if __name__ == "__main__":
    main()
