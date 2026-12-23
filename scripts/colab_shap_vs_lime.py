r"""Do SHAP and LIME agree on the shipped strict cascade? (paper/PROTOCOL_SHAP_VS_LIME.md). For Google Colab; public NHANES only.

Colab (CPU is fine, about 15-30 minutes):
    !git clone --depth 1 https://github.com/Kavinhbn/Fin_project
    !python Fin_project/scripts/colab_shap_vs_lime.py
Installs `lime` if missing, downloads the public CDC files, prints PASTE FROM HERE / PASTE TO HERE, writes reports/shap_vs_lime_*.json.
--quick (10 patients) is a code test whose numbers are NOT for reporting. Refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc  # clones/finds the repository and puts it on sys.path

ROOT = euc.ROOT
if importlib.util.find_spec("lime") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lime"], check=False)
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import nhanes
from explainability.mediation import MEDIATORS, all_input_columns
from models.cascade import CascadeModel, xgb_factory

RAW = ROOT / "data" / "raw"
TOP = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def head_fn(model, cols: list[str], name: str):
    def f(arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr, columns=cols)
        if name == "cvd":
            return np.asarray(model.predict_proba(df)["cvd"])
        return np.asarray(model.level1_proba(df)[MEDIATORS[0] if name == "diabetes" else MEDIATORS[1]])
    return f


def head_columns(model, name: str, cols: list[str]) -> list[str]:
    return cols if name == "cvd" else [c for c in cols if c in model.columns_[name]]


def shap_values(model, cols: list[str], bg: np.ndarray, row: np.ndarray, name: str, seed: int) -> dict[str, float]:
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    explainer = shap.PermutationExplainer(head_fn(model, cols, name), masker, seed=seed)
    vals = explainer(row[None, :], max_evals=2 * len(cols) * 8 + 1, batch_size=128, silent=True).values[0]
    return dict(zip(cols, map(float, vals), strict=True))


def lime_values(model, cols: list[str], bg: np.ndarray, row: np.ndarray, name: str, seed: int) -> dict[str, float]:
    ex = LimeTabularExplainer(bg, feature_names=cols, mode="regression", random_state=seed, discretize_continuous=True)
    exp = ex.explain_instance(row, head_fn(model, cols, name), num_features=len(cols), num_samples=2000)
    # Regression mode keeps the real weights under key 1 and stores their negation under key 0 (lime_tabular.explain_instance),
    # so the first entry has every sign flipped: always read key 1.
    weights = exp.local_exp[1]
    return {cols[i]: float(w) for i, w in weights}


def top(a: dict[str, float], keys: list[str]) -> set[str]:
    return set(sorted(keys, key=lambda k: -abs(a.get(k, 0.0)))[:TOP])


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b)


def summarise(v: list[float], rng: np.random.RandomState, boot: int) -> dict:
    arr = np.asarray(v, dtype=float)
    arr = arr[~np.isnan(arr)]
    bs = [arr[rng.randint(0, len(arr), len(arr))].mean() for _ in range(boot)]
    return {"mean": float(arr.mean()), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])], "n": len(arr)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patients", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="10 patients; numbers are NOT for reporting")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"shap_vs_lime_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    logging.disable(logging.WARNING)
    set_global_seed()
    years = {letter: int(span.split("-")[0]) for letter, span in nhanes.CYCLES.items()}
    euc.ensure_files([(c, letter, y) for letter, y in years.items() for c in nhanes.COMPONENTS], RAW)
    df = nhanes.build_dataset(RAW)
    train, test = df[df["CYCLE"] != "J"].reset_index(drop=True), df[df["CYCLE"] == "J"]
    # The committed bundle cannot be unpickled with Colab's newer pandas/scikit-learn: refit the shipped design with the identical recipe
    # of models/package.py (strict cascade, shipped hyper-parameters, 2005-2016; background = 500 training rows, seed 42). Amendment 1.
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    log("refitting the shipped strict cascade ...")
    model = CascadeModel(xgb_factory(params), "strict").fit(train, train[list(TARGETS)].astype(int))
    background = train.sample(500, random_state=SEED)
    cols = all_input_columns(model)
    med = train[cols].median()
    bg_lime = background[cols].fillna(med).to_numpy(dtype=float)
    bg_shap = background[cols].sample(50, random_state=SEED).fillna(med).to_numpy(dtype=float)
    n = 10 if args.quick else args.patients
    rows = test[cols].sample(n, random_state=42).fillna(med).to_numpy(dtype=float)
    metrics: dict[str, dict[str, list[float]]] = {d: {k: [] for k in ("shap_lime_top5_jaccard", "spearman_abs", "sign_agreement_top5",
                                                                       "shap_self_top5_jaccard", "lime_self_top5_jaccard")} for d in TARGETS}
    for i, row in enumerate(rows):
        for d in TARGETS:
            keys = head_columns(model, d, cols)
            s0, s1 = shap_values(model, cols, bg_shap, row, d, 0), shap_values(model, cols, bg_shap, row, d, 1)
            l0, l1 = lime_values(model, cols, bg_lime, row, d, 0), lime_values(model, cols, bg_lime, row, d, 1)
            ts, tl = top(s0, keys), top(l0, keys)
            m = metrics[d]
            m["shap_lime_top5_jaccard"].append(jaccard(ts, tl))
            rho = spearmanr([abs(s0[k]) for k in keys], [abs(l0.get(k, 0.0)) for k in keys]).statistic
            m["spearman_abs"].append(float(rho))
            m["sign_agreement_top5"].append(float(np.mean([np.sign(s0[k]) == np.sign(l0.get(k, 0.0)) for k in ts])))
            m["shap_self_top5_jaccard"].append(jaccard(ts, top(s1, keys)))
            m["lime_self_top5_jaccard"].append(jaccard(tl, top(l1, keys)))
        if (i + 1) % 10 == 0 or i + 1 == n:
            log(f"{i + 1}/{n} patients")
    rng = np.random.RandomState(SEED)
    res = {d: {k: summarise(v, rng, 50 if args.quick else args.boot) for k, v in m.items()} for d, m in metrics.items()}
    lines = ["=== PASTE FROM HERE ===", f"SHAP vs LIME | {n} patients" + (" | QUICK: NOT REPORTABLE" if args.quick else ""),
             "| Disease | SHAP-LIME top-5 overlap | Spearman (abs) | Sign agreement top-5 | SHAP self-stability | LIME self-stability |",
             "|---|---|---|---|---|---|"]
    for d in TARGETS:
        r = res[d]
        cells = [f"{r[k]['mean']:.2f} [{r[k]['ci95'][0]:.2f}, {r[k]['ci95'][1]:.2f}]" for k in
                 ("shap_lime_top5_jaccard", "spearman_abs", "sign_agreement_top5", "shap_self_top5_jaccard", "lime_self_top5_jaccard")]
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    lines.append("=== PASTE TO HERE ===")
    print("\n".join(lines))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "protocol": "paper/PROTOCOL_SHAP_VS_LIME.md",
                               "environment": f"python {platform.python_version()}, shap {shap.__version__}", "patients": n,
                               "results": res}, indent=1), encoding="utf-8")
    log(f"written {out}" + ("  (QUICK: not reportable)" if args.quick else ""))


if __name__ == "__main__":
    main()
