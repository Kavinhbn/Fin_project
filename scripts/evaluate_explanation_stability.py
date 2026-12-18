"""Do the cascade's explanations drift across NHANES cycles, beyond ordinary retraining noise?

Design (strict mode, tuned XGBoost params from reports/best_params.json):
  * Training windows are non-overlapping groups of cycles (default D+E, F+G, H+I = 2005-2016).
  * Each window gets R replicate cascades, each fitted on a random subsample (default 50%, the same
    size for every model) of that window. Models of the SAME window differ only by which people were
    sampled: that is the retraining-noise floor. Models of DIFFERENT windows differ by time as well.
  * Every model explains the same fixed reference patients, drawn from the newest cycle (default J,
    2017-18), which no model was trained on, against one shared background sample.
  * Distances between explanations (llm-free; see explainability/stability.py) are compared across
    vs within windows with a permutation test on the model labels.
  * VIGOROUS_ACTIVITY is dropped: NHANES did not collect it in cycle D,
    so keeping them would measure a questionnaire change, not the model.

Descriptive and small: one reference cycle, one model family, R models per window. See the
"limitations" block written into the output file before quoting any number.

Usage: .venv\\Scripts\\python scripts\\evaluate_explanation_stability.py [--replicates 5] [--n-reference 120]
Slow (tens of minutes): per-model results are cached in --cache-dir so a stopped run resumes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing.features import BASE_FEATURES, BP_FEATURES, CORE_FEATURES, GLUCOSE_FEATURES
from data_preprocessing.nhanes import CYCLES, build_dataset
from explainability.mediation import (
    FEATURE_LABEL,
    all_input_columns,
    cascade_attribution,
    head_attributions,
)
from explainability.stability import (
    HEADS,
    ModelExplanations,
    distance_matrices,
    global_importance,
    summarize,
    training_sample,
)
from models.cascade import CascadeModel, xgb_factory

STRUCTURALLY_MISSING = ["VIGOROUS_ACTIVITY"]  # not collected in cycle D (the alcohol question is no longer an input)
SHARE_KEYS = ("direct", "via_diabetes", "via_hypertension")
LIMITATIONS = [
    "Descriptive study on one model family (XGBoost cascade, strict mode) and one reference cycle; it says nothing about other models or populations.",
    "R models per window means few pairs: p-values come from a permutation test over model labels, are not adjusted for the many correlated metrics, and have little power. Look at the effect sizes, not only p.",
    "Explanations are Shapley estimates from a permutation explainer with few permutations; that estimation noise is the same for within- and cross-window pairs and is part of the floor.",
    "Attributions describe what the model does with its inputs, not causal effects in patients.",
    "Labels are self-reported (CVD) or derived from measurements (diabetes, hypertension); how NHANES collects them may itself change between cycles.",
    "Reference patients are complete-case adults from the reference cycle (about a third of them: lipids and glucose come from the fasting subsample), so they are not a random cut of the population; AUROC is computed on ALL adults of that cycle.",
    "All models share one fixed background sample for the Shapley estimates, so differences come from the models, not from different baselines. A deployed model would use its own background, which can add further change.",
]


def overlap_limitation(frac: float, disjoint: bool) -> str:
    if disjoint:
        return ("Same-window models are trained on DISJOINT chunks, so the within-window floor carries no shared-row bias; "
                f"the price is small models ({frac:.0%} of the smallest window each), which makes every explanation noisier.")
    return (f"Same-window models are independent {frac:.0%} subsamples of one window, so each pair shares about {frac:.0%} of its "
            "training rows while cross-window models share none. The within-window floor is therefore biased LOW and cross-minus-within "
            "overstates drift; the --disjoint run removes this bias.")


def window_label(letters: str) -> str:
    return f"{CYCLES[letters[0]][:4]}-{CYCLES[letters[-1]][-4:]}"


def parse_windows(spec: str, reference: str) -> dict[str, list[str]]:
    """'DE,FG,HI' -> {'DE': ['D','E'], ...}; cycles must exist, not repeat and not be the reference."""
    windows: dict[str, list[str]] = {}
    seen: set[str] = set()
    for chunk in spec.split(","):
        letters = [c for c in chunk.strip().upper()]
        if not letters:
            continue
        bad = [c for c in letters if c not in CYCLES]
        if bad:
            raise SystemExit(f"unknown cycle letters {bad}; known: {sorted(CYCLES)}")
        if reference in letters:
            raise SystemExit(f"reference cycle {reference} must not be in a training window")
        if seen & set(letters):
            raise SystemExit(f"cycle repeated across windows: {sorted(seen & set(letters))}")
        seen |= set(letters)
        windows["".join(letters)] = letters
    if len(windows) < 2:
        raise SystemExit("need at least two windows to compare")
    return windows


def subsample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    idx = np.random.default_rng(seed).choice(len(df), size=n, replace=False)
    return df.iloc[np.sort(idx)].reset_index(drop=True)


def explain_model(model: CascadeModel, ref: pd.DataFrame, background: pd.DataFrame, n_background: int,
                  permutations: int, tag: str) -> tuple[np.ndarray, np.ndarray]:
    """phi (patients, heads, features) and CVD shares (patients, 3) for each reference patient."""
    cols = all_input_columns(model)
    phi = np.zeros((len(ref), len(HEADS), len(cols)))
    shares = np.zeros((len(ref), len(SHARE_KEYS)))
    for i in range(len(ref)):
        x = ref.iloc[[i]]
        heads = head_attributions(model, x, background, n_background=n_background, permutations=permutations)
        for h, head in enumerate(HEADS):
            phi[i, h, :] = [heads[head][c] for c in cols]
        s = cascade_attribution(model, x, background, n_background=n_background, permutations=permutations).shares()
        shares[i, :] = [s[k] for k in SHARE_KEYS]
        if (i + 1) % 20 == 0 or i + 1 == len(ref):
            print(f"    {tag}: explained {i + 1}/{len(ref)} patients", flush=True)
    return phi, shares


def top_drivers(models: list[ModelExplanations], head_index: int, cols: list[str], usable: list[int], k: int = 5) -> list[str]:
    """Top-k features of a head by mean |attribution|, averaged over the window's replicate models."""
    importance = np.mean([global_importance(m.phi[:, head_index, usable]) for m in models], axis=0)
    return [FEATURE_LABEL.get(cols[usable[i]], cols[usable[i]]) for i in np.argsort(-importance)[:k]]


def fingerprint(config: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--windows", default="DE,FG,HI", help="comma-separated groups of cycle letters")
    p.add_argument("--reference", default="J", help="cycle explained by every model; never trained on")
    p.add_argument("--replicates", type=int, default=5, help="models per window")
    p.add_argument("--frac", type=float, default=0.5, help="fraction of the smallest window each model trains on")
    p.add_argument("--n-reference", type=int, default=120)
    p.add_argument("--n-background", type=int, default=50)
    p.add_argument("--permutations", type=int, default=8, help="SHAP permutations (the API uses 8)")
    p.add_argument("--n-perm", type=int, default=5000, help="label permutations for the drift test")
    p.add_argument("--out", default="reports/explanation_stability.json")
    p.add_argument("--disjoint", action="store_true",
                   help="train same-window replicates on disjoint chunks (needs replicates * frac <= 1)")
    p.add_argument("--cache-dir", default=None, help="default reports/explanation_stability_cache[_disjoint]")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--inputs", choices=("original", "extended"), default="extended",
                   help="original = the first 15-input configuration (reports/explanation_stability[_disjoint].json); "
                        "extended = all current inputs (reports/explanation_stability[_disjoint]_ext.json)")
    args = p.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --out <new path> or --overwrite.")
    if not 0 < args.frac <= 1 or args.replicates < 2:
        raise SystemExit("--frac must be in (0, 1] and --replicates >= 2 (a within-window floor needs two models)")
    if args.disjoint and args.replicates * args.frac > 1 + 1e-9:
        raise SystemExit(f"--disjoint needs replicates * frac <= 1 (got {args.replicates} * {args.frac}); "
                         "e.g. --replicates 4 --frac 0.25")
    windows = parse_windows(args.windows, args.reference.upper())
    reference_cycle = args.reference.upper()

    t_start = time.time()
    set_global_seed()
    params = {k: v for k, v in json.loads(Path("reports/best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    data = build_dataset().drop(columns=STRUCTURALLY_MISSING)
    # "original" reproduces the first 15-input study (13 core inputs minus the two structurally missing ones, plus
    # glucose/HbA1c and blood pressure for the CVD head); those committed reports also used the best_params.json that
    # preceded the extended-input retrain. "extended" uses every current input.
    base_inputs = CORE_FEATURES if args.inputs == "original" else BASE_FEATURES
    feature_cols = sorted({*base_inputs, *GLUCOSE_FEATURES, *BP_FEATURES} - set(STRUCTURALLY_MISSING))

    train_pool = data[data["CYCLE"].isin([c for ls in windows.values() for c in ls])]
    n_by_window = {w: int(data["CYCLE"].isin(ls).sum()) for w, ls in windows.items()}
    n_model = int(args.frac * min(n_by_window.values()))
    jdata = data[data["CYCLE"] == reference_cycle].reset_index(drop=True)
    complete = jdata[jdata[feature_cols].notna().all(axis=1)].reset_index(drop=True)
    n_ref = min(args.n_reference, len(complete))
    ref = subsample(complete, n_ref, SEED)
    pool_complete = train_pool[train_pool[feature_cols].notna().all(axis=1)].reset_index(drop=True)
    background = subsample(pool_complete, args.n_background, SEED)[feature_cols]
    print(f"rows per window {n_by_window}; each model trains on {n_model}; reference cycle {reference_cycle}: "
          f"{len(jdata)} adults, {len(complete)} complete-case, explaining {n_ref}", flush=True)

    config = {"windows": windows, "reference": reference_cycle, "replicates": args.replicates, "frac": args.frac,
              "n_model": n_model, "n_reference": n_ref, "n_background": args.n_background,
              "permutations": args.permutations, "params": params, "features": feature_cols, "seed": SEED}
    if args.disjoint:
        config["disjoint"] = True  # only added when set, so default-mode caches keep their fingerprint
    fp = fingerprint(config)
    cache = Path(args.cache_dir or ("reports/explanation_stability_cache_disjoint" if args.disjoint
                                    else "reports/explanation_stability_cache"))
    cache.mkdir(parents=True, exist_ok=True)

    models: list[ModelExplanations] = []
    model_rows: list[dict[str, Any]] = []
    cols_ref: list[str] | None = None
    usable: list[list[int]] | None = None
    y_ref = jdata[list(TARGETS)].astype(int)

    for w_i, (w, letters) in enumerate(windows.items()):
        window_df = data[data["CYCLE"].isin(letters)].reset_index(drop=True)
        for k in range(args.replicates):
            tag = f"{w}#{k}"
            f = cache / f"{w}_{k}.npz"
            cached = np.load(f, allow_pickle=False) if f.exists() else None
            if cached is not None and str(cached["fingerprint"]) == fp:
                print(f"[{tag}] loaded from cache", flush=True)
                phi, shares, auroc = cached["phi"], cached["shares"], cached["auroc"]
                cols, usable_idx = list(cached["cols"]), [list(map(int, cached[f"usable_{h}"])) for h in HEADS]
            else:
                t0 = time.time()
                rows = training_sample(len(window_df), n_model, SEED + 1000 * (w_i + 1), k, args.disjoint)
                train = window_df.iloc[rows].reset_index(drop=True)
                model = CascadeModel(xgb_factory(params), "strict").fit(train, train[list(TARGETS)].astype(int))
                proba = model.predict_proba(jdata)
                auroc = np.array([roc_auc_score(y_ref[t], proba[t]) for t in TARGETS])
                cols = all_input_columns(model)
                usable_idx = [[cols.index(c) for c in model.columns_[t]] if t != "cvd" else list(range(len(cols)))
                              for t in TARGETS]
                print(f"[{tag}] fitted in {time.time() - t0:.0f}s; AUROC on {reference_cycle}: "
                      f"{dict(zip(TARGETS, auroc.round(3).tolist(), strict=True))}", flush=True)
                phi, shares = explain_model(model, ref, background, args.n_background, args.permutations, tag)
                arrays: dict[str, Any] = {"fingerprint": fp, "phi": phi, "shares": shares, "auroc": auroc,
                                          "cols": np.array(cols)}
                arrays.update({f"usable_{h}": np.array(u) for h, u in zip(HEADS, usable_idx, strict=True)})
                np.savez_compressed(f, **arrays)
                print(f"[{tag}] done in {time.time() - t0:.0f}s", flush=True)
            if cols_ref is None:
                cols_ref, usable = cols, usable_idx
            elif cols != cols_ref or usable_idx != usable:
                raise SystemExit("feature order or usable features differ between models; cannot compare them")
            models.append(ModelExplanations(w, k, phi, shares))
            model_rows.append({"window": w, "replicate": k, "auroc_reference": dict(zip(TARGETS, map(float, auroc), strict=True)),
                               "mean_cvd_shares": dict(zip(SHARE_KEYS, map(float, shares.mean(axis=0)), strict=True))})

    assert cols_ref is not None and usable is not None
    mats = distance_matrices(models, usable)
    order = list(windows)
    window_ids = [m.window for m in models]
    metrics = {name: summarize(m, window_ids, order, args.n_perm, SEED) for name, m in sorted(mats.items())}

    per_window: dict[str, Any] = {}
    for w, letters in windows.items():
        mem = [m for m in models if m.window == w]
        rows = data[data["CYCLE"].isin(letters)]
        per_window[w] = {
            "years": window_label(w), "rows": n_by_window[w],
            "prevalence": {t: round(float(rows[t].mean()), 4) for t in TARGETS},
            "mean_cvd_shares": dict(zip(SHARE_KEYS, map(float, np.mean([m.shares.mean(axis=0) for m in mem], axis=0)), strict=True)),
            "auroc_reference_mean": {t: float(np.mean([r["auroc_reference"][t] for r in model_rows if r["window"] == w])) for t in TARGETS},
            "auroc_reference_sd": {t: float(np.std([r["auroc_reference"][t] for r in model_rows if r["window"] == w])) for t in TARGETS},
            "top_drivers": {head: top_drivers(mem, h, cols_ref, usable[h]) for h, head in enumerate(HEADS)},
        }

    p_values = {name: s["p_value"] for name, s in metrics.items()}
    report = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runtime_s": round(time.time() - t_start),
        "config": {**config, "n_label_permutations": args.n_perm, "windows_years": {w: window_label(w) for w in windows},
                   "dropped_features": STRUCTURALLY_MISSING},
        "reference": {"cycle": reference_cycle, "adults": len(jdata), "complete_case": len(complete), "explained": n_ref},
        "per_window": per_window,
        "models": model_rows,
        "metrics": metrics,
        "n_metrics": len(metrics),
        "bonferroni_alpha": 0.05 / len(metrics),
        "metrics_with_p_below_0.05": sorted(k for k, v in p_values.items() if v < 0.05),
        "distance_matrices": {k: np.round(v, 5).tolist() for k, v in mats.items()},
        "model_order": [f"{m.window}#{m.replicate}" for m in models],
        "disjoint": args.disjoint,
        "limitations": [*LIMITATIONS, overlap_limitation(args.frac, args.disjoint)],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=1, default=float))
    print(f"\nwrote {out_path} in {time.time() - t_start:.0f}s")
    print(f"{'metric':28s} {'within':>8s} {'cross':>8s} {'diff':>8s} {'p':>8s}")
    for name, s in metrics.items():
        print(f"{name:28s} {s['within_mean']:8.3f} {s['cross_mean']:8.3f} {s['drift_statistic']:8.3f} {s['p_value']:8.4f}")


if __name__ == "__main__":
    main()
