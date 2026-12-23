r"""Inflation audit for Google Colab: how much do common shortcuts raise the score on the SAME data? Protocol: paper/PROTOCOL_INFLATION_AUDIT.md.

S0 honest (strict inputs, train 2005-2016, score 2017-18) against, one at a time:
  S1 label-defining inputs, S2 consequence-of-care inputs, S3 random split, S4 SMOTE before the split, S5 best of 8 models picked on the
  test set, and ALL of them stacked. Reports AUROC (with intervals) and plain accuracy next to "always healthy" accuracy.
Nothing here changes the shipped model; the numbers show inflation, not achievement. Public NHANES only - NEVER the Korean (KNHANES) files.

Colab (CPU is fine, about 15-30 minutes):
    !git clone --depth 1 https://github.com/Kavinhbn/Fin_project
    !python Fin_project/scripts/colab_inflation_audit.py
It downloads the public CDC files itself and prints a block between PASTE FROM HERE / PASTE TO HERE. --quick is a tiny code test whose numbers
are NOT for reporting. --no-cdq skips the chest-pain questionnaire files. Refuses to overwrite --out.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc  # clones/finds the repository and puts it on sys.path

ROOT = euc.ROOT
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import nhanes
from data_preprocessing.features import select_features
from models.cascade import xgb_factory

RAW = ROOT / "data" / "raw"
SPLIT_SEED = 42
BPQ_EXTRA = ["BPQ080", "BPQ090D"]            # told high cholesterol; told to take cholesterol medicine
CDQ_EXTRA = ["CDQ001", "CDQ010"]             # chest pain ever; short of breath on stairs (age 40+)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ data
def yes_no(s: pd.Series) -> pd.Series:
    return s.map({1.0: 1.0, 2.0: 0.0})        # 7/9 (refused/don't know) and blanks stay missing


def load(with_cdq: bool) -> tuple[pd.DataFrame, list[str]]:
    years = {letter: int(span.split("-")[0]) for letter, span in nhanes.CYCLES.items()}
    euc.ensure_files([(c, letter, y) for letter, y in years.items() for c in nhanes.COMPONENTS], RAW)
    df = nhanes.build_dataset(RAW)
    extra: list[str] = []
    frames = []
    for letter in years:
        t = pd.read_sas(RAW / f"BPQ_{letter}.xpt", format="xport")[["SEQN", *BPQ_EXTRA]].drop_duplicates("SEQN")
        frames.append(t.assign(CYCLE=letter))
    bpq = pd.concat(frames, ignore_index=True)
    for c in BPQ_EXTRA:
        bpq[c] = yes_no(bpq[c])
    df = df.merge(bpq, on=["SEQN", "CYCLE"], how="left")
    extra += BPQ_EXTRA
    if with_cdq:
        try:
            euc.ensure_files([("CDQ", letter, y) for letter, y in years.items()], RAW)
            frames = []
            for letter in years:
                t = pd.read_sas(RAW / f"CDQ_{letter}.xpt", format="xport")
                frames.append(t[["SEQN", *[c for c in CDQ_EXTRA if c in t.columns]]].drop_duplicates("SEQN").assign(CYCLE=letter))
            cdq = pd.concat(frames, ignore_index=True)
            for c in CDQ_EXTRA:
                cdq[c] = yes_no(cdq[c]) if c in cdq else np.nan
            df = df.merge(cdq, on=["SEQN", "CYCLE"], how="left")
            extra += CDQ_EXTRA
        except (SystemExit, OSError, KeyError, ValueError) as e:
            log(f"CDQ files unavailable ({e}); S2 runs without chest-pain questions")
    return df, extra


# ------------------------------------------------------------------------------------------------ models
def cols(disease: str, mode: str, extra: list[str], df: pd.DataFrame) -> list[str]:
    base = select_features(disease, "full" if mode in ("leak", "all") else "strict")
    if mode in ("consequence", "all"):
        base = [*base, *extra]
    return [c for c in dict.fromkeys(base) if c in df.columns]


def candidates(params: dict) -> dict[str, Any]:
    imp = lambda: SimpleImputer(strategy="median")
    out: dict[str, Any] = {
        "logistic": lambda: make_pipeline(imp(), StandardScaler(), LogisticRegression(max_iter=2000)),
        "random forest": lambda: make_pipeline(imp(), RandomForestClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
        "extra trees": lambda: make_pipeline(imp(), ExtraTreesClassifier(300, min_samples_leaf=5, n_jobs=-1, random_state=SEED)),
        "xgboost shipped": xgb_factory(params),
    }
    for depth, lr in ((2, 0.05), (6, 0.05), (3, 0.2), (6, 0.2)):
        out[f"xgboost d{depth} lr{lr}"] = xgb_factory({**params, "max_depth": depth, "learning_rate": lr})
    return out


def smote_all(df: pd.DataFrame, features: list[str], disease: str) -> pd.DataFrame:
    """The shortcut: impute and oversample ALL rows before splitting (so synthetic neighbours of training rows land in the test set)."""
    from imblearn.over_sampling import SMOTE
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(df[features]), columns=features)
    Xs, ys = SMOTE(random_state=SEED).fit_resample(X, df[disease].astype(int))
    return Xs.assign(**{disease: ys.to_numpy()})


def run(name: str, df: pd.DataFrame, extra: list[str], params: dict, *, mode: str, split: str, smote: bool, best_of: bool,
        boot: int, quick: bool) -> dict[str, Any]:
    models = candidates(params) if best_of else {"xgboost shipped": xgb_factory(params)}
    per: dict[str, Any] = {}
    for d in TARGETS:
        feats = cols(d, mode, extra, df)
        data = smote_all(df, feats, d) if smote else df
        if split == "temporal":
            tr, te = data[df["CYCLE"] != "J"], data[df["CYCLE"] == "J"]
        else:
            tr, te = train_test_split(data, test_size=0.2, random_state=SPLIT_SEED, stratify=data[d].astype(int))
        y_tr, y_te = tr[d].astype(int).to_numpy(), te[d].astype(int).to_numpy()
        scores = {}
        for m, factory in models.items():
            p = factory().fit(tr[feats], y_tr).predict_proba(te[feats])[:, 1]
            scores[m] = (roc_auc_score(y_te, p), p)
        chosen = max(scores, key=lambda m: scores[m][0])       # S5's shortcut: choose on the test set itself
        p = scores[chosen][1]
        rng = np.random.RandomState(SEED)
        idx = rng.randint(0, len(y_te), size=(20 if quick else boot, len(y_te)))
        bs = [roc_auc_score(y_te[i], p[i]) for i in idx if 0 < y_te[i].sum() < len(i)]
        per[d] = {"auroc": float(scores[chosen][0]), "ci95": [float(v) for v in np.percentile(bs, [2.5, 97.5])],
                  "model": chosen, "accuracy": float(accuracy_score(y_te, p >= 0.5)),
                  "always_healthy_accuracy": float(1 - y_te.mean()), "n_test": len(y_te), "n_inputs": len(feats),
                  "_p": p, "_y": y_te}
    res = {"macro_auroc": float(np.mean([per[d]["auroc"] for d in TARGETS])),
           "macro_accuracy": float(np.mean([per[d]["accuracy"] for d in TARGETS])),
           "macro_always_healthy_accuracy": float(np.mean([per[d]["always_healthy_accuracy"] for d in TARGETS])), "per_disease": per}
    log(f"{name:28s} AUROC {res['macro_auroc']:.3f}  accuracy {res['macro_accuracy']:.3f}  (always 'healthy': "
        f"{res['macro_always_healthy_accuracy']:.3f})")
    return res


def paired(a: dict, b: dict, boot: int, quick: bool) -> dict[str, Any]:
    """Difference in macro AUROC (b minus a) on the same test rows."""
    y = {d: a["per_disease"][d]["_y"] for d in TARGETS}
    rng = np.random.RandomState(SEED)
    n = len(y[TARGETS[0]])
    idx = rng.randint(0, n, size=(20 if quick else boot, n))
    def macro(r: dict, i: np.ndarray) -> float:
        return float(np.mean([roc_auc_score(y[d][i], r["per_disease"][d]["_p"][i]) for d in TARGETS]))
    diffs = [macro(b, i) - macro(a, i) for i in idx]
    return {"difference": b["macro_auroc"] - a["macro_auroc"], "ci95": [float(v) for v in np.percentile(diffs, [2.5, 97.5])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--quick", action="store_true", help="tiny code test; numbers are NOT for reporting")
    ap.add_argument("--no-cdq", action="store_true", help="skip the chest-pain questionnaire files")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"inflation_audit_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    logging.disable(logging.WARNING)
    set_global_seed()
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    df, extra = load(not args.no_cdq)
    if args.quick:
        df = pd.concat([df[df["CYCLE"] != "J"].sample(4000, random_state=SEED), df[df["CYCLE"] == "J"].sample(1500, random_state=SEED)],
                       ignore_index=True)
    df = df.reset_index(drop=True)
    log(f"{len(df):,} adults 2005-2018; consequence inputs: {extra}")
    kw = {"boot": args.boot, "quick": args.quick}
    spec = {
        "S0 honest": {"mode": "strict", "split": "temporal", "smote": False, "best_of": False},
        "S1 label-defining inputs": {"mode": "leak", "split": "temporal", "smote": False, "best_of": False},
        "S2 consequence inputs": {"mode": "consequence", "split": "temporal", "smote": False, "best_of": False},
        "S3 random split": {"mode": "strict", "split": "random", "smote": False, "best_of": False},
        "S4 SMOTE before split": {"mode": "strict", "split": "random", "smote": True, "best_of": False},
        "S5 best of 8 on test": {"mode": "strict", "split": "temporal", "smote": False, "best_of": True},
        "ALL shortcuts": {"mode": "all", "split": "random", "smote": True, "best_of": True},
    }
    res = {name: run(name, df, extra, params, **s, **kw) for name, s in spec.items()}
    pairs = {k: paired(res["S0 honest"], res[k], args.boot, args.quick)
             for k in ("S1 label-defining inputs", "S2 consequence inputs", "S5 best of 8 on test")}
    for r in res.values():
        for d in TARGETS:
            r["per_disease"][d].pop("_p")
            r["per_disease"][d].pop("_y")
    env = f"python {platform.python_version()}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}"
    lines = ["=== PASTE FROM HERE ===", f"inflation audit | {env}" + (" | QUICK: NOT REPORTABLE" if args.quick else ""),
             "| Scenario | Macro AUROC [95% CI of each disease averaged] | Diabetes | Hypertension | CVD | Accuracy | Always 'healthy' |",
             "|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        lo = np.mean([r["per_disease"][d]["ci95"][0] for d in TARGETS])
        hi = np.mean([r["per_disease"][d]["ci95"][1] for d in TARGETS])
        lines.append(f"| {name} | {r['macro_auroc']:.3f} [{lo:.3f}, {hi:.3f}] | " + " | ".join(f"{r['per_disease'][d]['auroc']:.3f}" for d in TARGETS)
                     + f" | {r['macro_accuracy']:.3f} | {r['macro_always_healthy_accuracy']:.3f} |")
    lines += [f"paired vs S0: {k}: {v['difference']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]" for k, v in pairs.items()]
    lines += [f"S5 chosen models: {[res['S5 best of 8 on test']['per_disease'][d]['model'] for d in TARGETS]}", "=== PASTE TO HERE ==="]
    print("\n".join(lines))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick,
                               "protocol": "paper/PROTOCOL_INFLATION_AUDIT.md", "environment": env, "consequence_inputs": extra,
                               "results": res, "paired_vs_S0": pairs}, indent=1), encoding="utf-8")
    log(f"written {out}" + ("  (QUICK: not reportable)" if args.quick else ""))


if __name__ == "__main__":
    main()
