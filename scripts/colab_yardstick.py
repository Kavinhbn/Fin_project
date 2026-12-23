r"""Published recipes re-built on ONE common yardstick (paper/PROTOCOL_COMMON_YARDSTICK.md). For Google Colab; public NHANES only.

Train 2005-2016, score 2017-18 with our labels: Yu 2010 (SVM), Dinh 2019 (XGBoost, no-lab and lab), KNHANES 2023 (4 and 7 inputs, undiagnosed
diabetes), TriScreen-MTL 2026 (shared-bottom network, plus XGBoost on the same inputs) against our shipped strict cascade and screening model.
Nothing is adopted. NEVER use this with the Korean (KNHANES) files.

Colab (CPU is fine, about 20-40 minutes):
    !git clone --depth 1 https://github.com/Kavinhbn/Fin_project
    !python Fin_project/scripts/colab_yardstick.py
It downloads the public CDC files, prints a block between PASTE FROM HERE / PASTE TO HERE and writes reports/yardstick_*.json.
--quick is a tiny code test whose numbers are NOT for reporting. --no-torch skips TRI-MTL (shown as NOT RUN). Refuses to overwrite --out.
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
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc  # clones/finds the repository and puts it on sys.path

ROOT = euc.ROOT
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import nhanes
from models.cascade import CascadeModel, xgb_factory
from models.screening import ScreeningModel, knows_diagnosis

RAW = ROOT / "data" / "raw"
EXTRA = {"BMX": ["BMXWT", "BMXHT", "BMXWAIST", "BMXLEG"],
         "BIOPRO": ["LBXSTP", "LBXSAPSI", "LBXSTB", "LBXSCA", "LBXSPH", "LBXSIR", "LBXSC3SI", "LBXSCLSI", "LBXSKSI", "LBXSNASI"],
         "CBC": ["LBXMCVSI"], "ALQ": ["ALQ101"], "BPQ": ["BPQ020"]}
RACE = [f"RACE_{k}" for k in range(1, 6)]
YU = ["FAM_DIABETES", "RIDAGEYR", *RACE, "BMXWT", "BMXHT", "BMXWAIST", "BMXBMI", "HTN_TOLD"]
DINH_NOLAB = ["RIDAGEYR", "SEX_MALE", *RACE, "EDUCATION", "INCOME_RATIO", "BMXWT", "BMXHT", "BMXWAIST", "BMXLEG", "BMXBMI", "SBP_MEAN",
              "DBP_MEAN", "BPXPLS", "SMOKER", "VIGOROUS_ACTIVITY", "FAM_DIABETES", "FAM_HEART_ATTACK", "ALCOHOL_12PLUS"]
DINH_LAB = [*DINH_NOLAB, "LBXTC", "LBDHDD", "LBDLDL", "LBXTR", "LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU",
            "LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW", "ACR"]
KN4 = ["SEX_MALE", "RIDAGEYR", "BPXPLS", "BMXWAIST"]
KN7 = ["SEX_MALE", "RIDAGEYR", "BMXWAIST", "FAM_DIABETES", "HTN_TOLD", "ALCOHOL_12PLUS", "SMOKER"]
TRI = ["RIDAGEYR", "BMXBMI", "BMXWAIST", "SBP_MEAN", "DBP_MEAN", "BPXPLS", "LBXTC", "LBDHDD", "LBXSAL", "LBXSTP", "LBXSBU", "LBXSUA",
       "LBXSATSI", "LBXSASSI", "LBXSAPSI", "LBXSGTSI", "LBXSTB", "LBXSCA", "LBXSPH", "LBXSIR", "LBXSC3SI", "LBXSCLSI", "LBXSKSI", "LBXSNASI",
       "LBXWBCSI", "LBXHGB", "LBXMCVSI", "LBXRDW", "LBXPLTSI", "SEX_MALE", "SMOKER"]
# What each paper itself reported (for the side-by-side column only; never used in any computation)
PUBLISHED = {
    "YU diabetes": "0.835 (Yu 2010 abstract, NHANES 1999-2004, scheme I)",
    "DINH-NOLAB diabetes": "0.862 (Dinh 2019 Table 5, XGBoost, 1999-2014, random 10-fold CV)",
    "DINH-LAB diabetes": "0.957 (Dinh 2019 Table 5)",
    "DINH-NOLAB cvd": "0.830 (Dinh 2019 Table 6, XGBoost, 2007-2014)",
    "DINH-LAB cvd": "0.838 (Dinh 2019 Table 6)",
    "KN-4 undiagnosed diabetes": "0.788 (KNHANES 2023 abstract, Korean external years 2019-20)",
    "KN-7 undiagnosed diabetes": "0.802 (KNHANES 2023 abstract)",
    "TRI-MTL diabetes": "0.875 (TriScreen-MTL 2026, NHANES 2021-23 temporal test)",
    "TRI-MTL cvd": "0.836 (TriScreen-MTL 2026)",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------------ data
def yes_no(s: pd.Series) -> pd.Series:
    return s.map({1.0: 1.0, 2.0: 0.0})


def egfr_ckd_epi_2021(scr: pd.Series, age: pd.Series, male: pd.Series) -> pd.Series:
    kappa = np.where(male == 1, 0.9, 0.7)
    alpha = np.where(male == 1, -0.302, -0.241)
    ratio = scr / kappa
    out = 142 * np.minimum(ratio, 1) ** alpha * np.maximum(ratio, 1) ** -1.200 * 0.9938 ** age * np.where(male == 1, 1.0, 1.012)
    return pd.Series(out, index=scr.index)


def load() -> pd.DataFrame:
    years = {letter: int(span.split("-")[0]) for letter, span in nhanes.CYCLES.items()}
    euc.ensure_files([(c, letter, y) for letter, y in years.items() for c in {*nhanes.COMPONENTS, *EXTRA}], RAW)
    df = nhanes.build_dataset(RAW)
    for comp, cols in EXTRA.items():
        parts = []
        for letter in years:
            t = pd.read_sas(RAW / f"{comp}_{letter}.xpt", format="xport").drop_duplicates("SEQN")
            for c in cols:
                if c not in t.columns:
                    t[c] = np.nan
            parts.append(t[["SEQN", *cols]].assign(CYCLE=letter))
        extra = pd.concat(parts, ignore_index=True)
        df = df.drop(columns=[c for c in cols if c in df.columns]).merge(extra, on=["SEQN", "CYCLE"], how="left")
    df["HTN_TOLD"] = yes_no(df["BPQ020"])
    df["ALCOHOL_12PLUS"] = yes_no(df["ALQ101"])           # not asked this way in 2017-18: blank there (protocol)
    for k in range(1, 6):
        df[f"RACE_{k}"] = (df["RIDRETH1"] == k).astype(float)
    egfr = egfr_ckd_epi_2021(df["LBXSCR"], df["RIDAGEYR"], df["SEX_MALE"])
    pos = (egfr < 60) | (df["ACR"] >= 30)
    neg = (egfr >= 60) & (df["ACR"] < 30)
    df["ckd"] = np.where(pos, 1.0, np.where(neg, 0.0, np.nan))
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ recipes
def xgb_default() -> Any:
    return xgboost.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1)


def downsample(X: pd.DataFrame, y: np.ndarray, rng: np.random.RandomState) -> tuple[pd.DataFrame, np.ndarray]:
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep = np.concatenate([pos, rng.choice(neg, size=min(len(neg), len(pos)), replace=False)])
    return X.iloc[keep], y[keep]


def fit_score(kind: str, Xtr: pd.DataFrame, ytr: np.ndarray, Xte: pd.DataFrame, params: dict, quick: bool) -> np.ndarray:
    rng = np.random.RandomState(SEED)
    if kind == "svm":
        n = min(len(ytr), 1500 if quick else 12000)
        idx = np.concatenate([rng.choice(np.flatnonzero(ytr == k), size=round(n * (ytr == k).mean()), replace=False) for k in (0, 1)])
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(kernel="rbf", gamma="scale", random_state=SEED))
        return m.fit(Xtr.iloc[idx], ytr[idx]).decision_function(Xte)
    if kind == "xgb_balanced":
        Xb, yb = downsample(Xtr, ytr, rng)
        return xgb_default().fit(Xb, yb).predict_proba(Xte)[:, 1]
    if kind == "xgb_default":
        return xgb_default().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    if kind == "logistic":
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
        return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    if kind == "xgb_shipped":
        return xgb_factory(params)().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    raise ValueError(kind)


def triscreen_mtl(train: pd.DataFrame, test: pd.DataFrame, quick: bool) -> dict[str, np.ndarray]:
    import torch
    from torch import nn
    heads = ["diabetes", "ckd", "cvd"]
    imp = SimpleImputer(strategy="median", add_indicator=True).fit(train[TRI])
    sc = StandardScaler().fit(imp.transform(train[TRI]))
    def prep(df: pd.DataFrame) -> np.ndarray:
        return sc.transform(imp.transform(df[TRI])).astype(np.float32)
    Xtr, Xte = prep(train), prep(test)
    Y = train[heads].to_numpy(np.float32)
    mask = ~np.isnan(Y)
    Y = np.nan_to_num(Y)
    preds = {h: np.zeros(len(test)) for h in ("diabetes", "cvd")}
    seeds = 1 if quick else 5
    for s in range(seeds):
        torch.manual_seed(SEED + s)
        rng = np.random.RandomState(SEED + s)
        perm = rng.permutation(len(Xtr))
        n_val = len(perm) // 10
        va, tr = perm[:n_val], perm[n_val:]
        net = nn.ModuleDict({"body": nn.Sequential(nn.Linear(Xtr.shape[1], 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(),
                                                   nn.Dropout(0.2)),
                             **{h: nn.Linear(64, 1) for h in heads}})
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss(reduction="none")
        def loss_on(idx: np.ndarray, net: Any = net, lossf: Any = lossf) -> torch.Tensor:
            x, y, m = torch.from_numpy(Xtr[idx]), torch.from_numpy(Y[idx]), torch.from_numpy(mask[idx].astype(np.float32))
            z = net["body"](x)
            out = torch.cat([net[h](z) for h in heads], dim=1)
            return (lossf(out, y) * m).sum() / m.sum().clamp(min=1)
        best, best_state, bad = np.inf, None, 0
        for _epoch in range(5 if quick else 60):
            net.train()
            for b in np.array_split(rng.permutation(tr), max(1, len(tr) // 256)):
                opt.zero_grad()
                loss_on(b).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = float(loss_on(va))
            if v < best - 1e-4:
                best, best_state, bad = v, {k: t.clone() for k, t in net.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 8:
                    break
        assert best_state is not None
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            z = net["body"](torch.from_numpy(Xte))
            for h in preds:
                preds[h] += torch.sigmoid(net[h](z)).numpy().ravel() / seeds
    return preds


# ------------------------------------------------------------------------------------------------ scoring
def auc_ci(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    bs = [roc_auc_score(y[i], p[i]) for i in idx]
    return {"auroc": float(roc_auc_score(y, p)), "ci95": [float(v) for v in np.percentile(bs, [2.5, 97.5])]}


def paired(y: np.ndarray, ours: np.ndarray, other: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    d = [roc_auc_score(y[i], ours[i]) - roc_auc_score(y[i], other[i]) for i in idx]
    return {"ours_minus_recipe": float(roc_auc_score(y, ours) - roc_auc_score(y, other)), "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--quick", action="store_true", help="tiny code test; numbers are NOT for reporting")
    ap.add_argument("--no-torch", action="store_true", help="skip TRI-MTL (reported as NOT RUN)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"yardstick_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    logging.disable(logging.WARNING)
    set_global_seed()
    torch_ok = False
    if not args.no_torch:
        if importlib.util.find_spec("torch") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch"], check=False)
        torch_ok = importlib.util.find_spec("torch") is not None
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    df = load()
    train, test = df[df["CYCLE"] != "J"].reset_index(drop=True), df[df["CYCLE"] == "J"].reset_index(drop=True)
    if args.quick:
        train, test = train.sample(5000, random_state=SEED).reset_index(drop=True), test.sample(1500, random_state=SEED).reset_index(drop=True)
    log(f"train {len(train):,} (2005-2016) | test {len(test):,} (2017-18) | torch: {torch_ok}")
    rng = np.random.RandomState(SEED)
    n_boot = 30 if args.quick else args.boot
    idx_all = rng.randint(0, len(test), size=(n_boot, len(test)))
    # The committed bundle cannot be unpickled with Colab's newer pandas/scikit-learn, so the shipped design is refitted with the identical
    # recipe of models/package.py (strict cascade, shipped hyper-parameters, 2005-2016). Protocol amendment 1.
    log("refitting the shipped strict cascade (models/package.py recipe) ...")
    shipped = CascadeModel(xgb_factory(params), "strict").fit(train, train[list(TARGETS)].astype(int))
    ours = shipped.predict_proba(test)
    res: dict[str, Any] = {"OURS": {d: auc_ci(test[d].astype(int).to_numpy(), ours[d].to_numpy(), idx_all) for d in TARGETS}}
    log("OURS " + "  ".join(f"{d} {res['OURS'][d]['auroc']:.3f}" for d in TARGETS))
    plan = [("YU", YU, "svm", ["diabetes"]), ("DINH-NOLAB", DINH_NOLAB, "xgb_balanced", ["diabetes", "cvd"]),
            ("DINH-LAB", DINH_LAB, "xgb_balanced", ["diabetes", "cvd"]), ("TRI-XGB", TRI, "xgb_shipped", ["diabetes", "cvd"])]
    pairs: dict[str, Any] = {}
    for name, cols, kind, diseases in plan:
        res[name] = {}
        for d in diseases:
            y = test[d].astype(int).to_numpy()
            p = fit_score(kind, train[cols], train[d].astype(int).to_numpy(), test[cols], params, args.quick)
            res[name][d] = auc_ci(y, p, idx_all)
            pairs[f"OURS - {name} {d}"] = paired(y, ours[d].to_numpy(), p, idx_all)
            log(f"{name:11s} {d:9s} {res[name][d]['auroc']:.3f}  ours-minus {pairs[f'OURS - {name} {d}']['ours_minus_recipe']:+.3f}")
    if torch_ok:
        tri = triscreen_mtl(train, test, args.quick)
        res["TRI-MTL"] = {}
        for d in ("diabetes", "cvd"):
            y = test[d].astype(int).to_numpy()
            res["TRI-MTL"][d] = auc_ci(y, tri[d], idx_all)
            pairs[f"OURS - TRI-MTL {d}"] = paired(y, ours[d].to_numpy(), tri[d], idx_all)
            log(f"TRI-MTL     {d:9s} {res['TRI-MTL'][d]['auroc']:.3f}  ours-minus {pairs[f'OURS - TRI-MTL {d}']['ours_minus_recipe']:+.3f}")
    else:
        res["TRI-MTL"] = "NOT RUN (torch unavailable or --no-torch)"
    # Undiagnosed diabetes: train on non-knowers (their target), score 2017-18 non-knowers
    kn_tr, kn_te = ~knows_diagnosis(train)["diabetes"].to_numpy(), ~knows_diagnosis(test)["diabetes"].to_numpy()
    tr_u, te_u = train[kn_tr].reset_index(drop=True), test[kn_te].reset_index(drop=True)
    yu = te_u["diabetes"].astype(int).to_numpy()
    idx_u = rng.randint(0, len(yu), size=(n_boot, len(yu)))
    ours_u = shipped.predict_proba(te_u)["diabetes"].to_numpy()
    und: dict[str, Any] = {"n": len(yu), "cases": int(yu.sum()), "OURS main": auc_ci(yu, ours_u, idx_u)}
    log("refitting the screening model (models/package_screening.py recipe) ...")
    ours_s = ScreeningModel().fit(train, params).predict_proba(te_u)["diabetes"].to_numpy()
    und["OURS screening"] = auc_ci(yu, ours_s, idx_u)
    for name, cols in (("KN-4", KN4), ("KN-7", KN7)):
        for kind in ("xgb_default", "logistic"):
            p = fit_score(kind, tr_u[cols], tr_u["diabetes"].astype(int).to_numpy(), te_u[cols], params, args.quick)
            und[f"{name} {kind}"] = auc_ci(yu, p, idx_u)
            pairs[f"OURS screening - {name} {kind} undiagnosed"] = paired(yu, ours_s, p, idx_u)
    res["undiagnosed_diabetes"] = und
    log("undiagnosed diabetes: " + "  ".join(f"{k} {v['auroc']:.3f}" for k, v in und.items() if isinstance(v, dict)))
    env = f"python {platform.python_version()}, scikit-learn {sklearn.__version__}, xgboost {xgboost.__version__}"
    lines = ["=== PASTE FROM HERE ===", f"common yardstick | {env}" + (" | QUICK: NOT REPORTABLE" if args.quick else ""),
             "| Recipe | Disease | AUROC on our test [95% CI] | Ours minus recipe [95% CI] | Published by the paper |", "|---|---|---|---|---|"]
    for name in ("YU", "DINH-NOLAB", "DINH-LAB", "TRI-MTL", "TRI-XGB"):
        if not isinstance(res.get(name), dict):
            lines.append(f"| {name} | - | {res.get(name)} | - | - |")
            continue
        for d, r in res[name].items():
            pr = pairs[f"OURS - {name} {d}"]
            lines.append(f"| {name} | {d} | {r['auroc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] | {pr['ours_minus_recipe']:+.3f} "
                         f"[{pr['ci95'][0]:+.3f}, {pr['ci95'][1]:+.3f}] | {PUBLISHED.get(f'{name} {d}', '-')} |")
    lines.append("| OURS | " + " / ".join(f"{d} {res['OURS'][d]['auroc']:.3f}" for d in TARGETS) + " | | | |")
    lines.append(f"undiagnosed diabetes (n={und['n']:,}, cases {und['cases']}): " + "; ".join(
        f"{k} {v['auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" for k, v in und.items() if isinstance(v, dict)))
    lines += [f"{k}: {v['ours_minus_recipe']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in pairs.items() if "undiagnosed" in k]
    lines.append("=== PASTE TO HERE ===")
    print("\n".join(lines))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "protocol": "paper/PROTOCOL_COMMON_YARDSTICK.md",
                               "environment": env, "published": PUBLISHED, "results": res, "paired": pairs}, indent=1), encoding="utf-8")
    log(f"written {out}" + ("  (QUICK: not reportable)" if args.quick else ""))


if __name__ == "__main__":
    main()
