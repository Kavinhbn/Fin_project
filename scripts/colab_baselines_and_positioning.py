r"""One file for Google Colab: neural tabular models and clinical risk scores as extra comparison models, plus a "how we differ" table.

Protocol (written before scoring): paper/PROTOCOL_NEURAL_AND_CLINICAL_BASELINES.md. Read it first: every setting below is fixed there.

What it does (NHANES 2005-2016 train, 2017-2018 test, strict mode, the same rows as the paper's comparison table):
  1. Refits the paper's comparison models (logistic regression, random forest, LightGBM, CatBoost, independent XGBoost, the cascade) and adds
     MLP, RealMLP, TabNet, TabTransformer (and TabPFN with --tabpfn) and a logistic model on age + sex + BMI. One run, identical rows.
  2. Scores two clinical risk scores for CVD: the Pooled Cohort Equations (2013) and Framingham 2008 general CVD, on the rows where they are
     defined, against the cascade on the SAME rows.
  3. Prints a Markdown table of how this work differs from CardioMeta, MEDWACS and Dinh et al. (cells about other papers state what was read).
Nothing here changes the shipped model. The neural models are NOT tuned (XGBoost was), and cycle J is not an untouched test: say both in the paper.

Colab use (a GPU makes the neural models much faster: Runtime > Change runtime type > T4 GPU):
    upload this file, then   !python colab_baselines_and_positioning.py          (add --tabpfn to include TabPFN)
It clones the public repository by itself, downloads the public CDC files (~84 small files), installs the neural libraries that are missing,
and prints everything between the PASTE FROM HERE / PASTE TO HERE lines. Expect roughly 30-90 minutes. --quick is a tiny test run: its numbers
are NOT for reporting. NEVER use this script with the Korean (KNHANES) files: they must not leave the author's own computer.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import logging
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO_URL = "https://github.com/Kavinhbn/Fin_project"
# module name -> pip name. Installed only when missing, and only when this file is run as a script.
OPTIONAL_LIBS = {"catboost": "catboost", "pytabkit": "pytabkit", "pytorch_tabnet": "pytorch-tabnet",
                 "tab_transformer_pytorch": "tab-transformer-pytorch"}
INSTALL_STATUS: dict[str, str] = {}


def find_or_clone_repo() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here.parent, Path.cwd(), Path.cwd() / "Fin_project"):
        if (cand / "data_preprocessing" / "nhanes.py").exists():
            return cand
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, "Fin_project"], check=True)
    return Path.cwd() / "Fin_project"


def install_missing_libs(want_tabpfn: bool) -> None:
    """pip-install what is missing BEFORE numpy/pandas are imported, so a changed package is never half-loaded. Failures are recorded, not hidden."""
    libs = dict(OPTIONAL_LIBS)
    if want_tabpfn:
        libs["tabpfn"] = "tabpfn"
    for module, pip_name in libs.items():
        how = "already installed"
        if importlib.util.find_spec(module) is None:
            print(f"installing {pip_name} ...", flush=True)
            done = subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], capture_output=True, text=True, check=False)
            if done.returncode != 0 or importlib.util.find_spec(module) is None:
                tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no message"]
                INSTALL_STATUS[module] = f"INSTALL FAILED: {tail[0][:160]}"
                continue
            how = "installed now"
        # a library can be present yet fail to import (pytabkit broke with torch 2.16): say so now, not after an hour of fitting
        check = subprocess.run([sys.executable, "-c", f"import {module}"], capture_output=True, text=True, check=False)
        if check.returncode == 0:
            INSTALL_STATUS[module] = how
        else:
            tail = (check.stderr or "").strip().splitlines()[-1:] or ["no message"]
            INSTALL_STATUS[module] = f"{how} BUT DOES NOT IMPORT: {tail[0][:160]}"


ROOT = find_or_clone_repo()
sys.path.insert(0, str(ROOT))
if __name__ == "__main__" and "--no-install" not in sys.argv:
    install_missing_libs("--tabpfn" in sys.argv)

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import models.cascade as cascade_mod
from common.config import SEED, TARGETS, set_global_seed
from data_preprocessing import nhanes
from models.cascade import CascadeModel, IndependentModel, xgb_factory
from models.evaluate import expected_calibration_error

RAW = ROOT / "data" / "raw"
LABEL = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD"}
NN_INNER_VALIDATION = 0.15
TABPFN_MAX_ROWS = 10_000
MODEL_LABELS = {
    "logistic_regression": "Logistic regression", "random_forest": "Random forest", "lightgbm": "LightGBM", "catboost": "CatBoost",
    "xgboost_independent": "XGBoost, independent heads", "xgboost_cascade": "XGBoost cascade (this work)",
    "age_sex_bmi": "Logistic, age + sex + BMI only", "mlp": "MLP 128-64-32", "realmlp": "RealMLP", "tabnet": "TabNet",
    "tabtransformer": "TabTransformer", "tabpfn": f"TabPFN (<= {TABPFN_MAX_ROWS:,} training rows)",
}
DEFAULT_MODELS = ["logistic_regression", "random_forest", "lightgbm", "catboost", "xgboost_independent", "xgboost_cascade", "age_sex_bmi",
                  "mlp", "realmlp", "tabnet", "tabtransformer"]


# ------------------------------------------------------------------------------------------------ data
def ensure_nhanes() -> None:
    url = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{comp}_{letter}.xpt"
    RAW.mkdir(parents=True, exist_ok=True)
    todo = [(c, letter) for letter in nhanes.CYCLES for c in nhanes.COMPONENTS
            if not ((RAW / f"{c}_{letter}.xpt").exists() and (RAW / f"{c}_{letter}.xpt").stat().st_size > 0)]
    if todo:
        print(f"downloading {len(todo)} CDC files ...", flush=True)
    failed = 0
    for i, (c, letter) in enumerate(todo, 1):
        year = int(nhanes.CYCLES[letter].split("-")[0])
        dest, ok = RAW / f"{c}_{letter}.xpt", False
        for attempt in range(3):
            try:
                req = urllib.request.Request(url.format(year=year, comp=c, letter=letter), headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    dest.write_bytes(r.read())
                ok = True
                break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(2 * (attempt + 1))
        failed += not ok
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}", flush=True)
    if failed:
        raise SystemExit(f"{failed} CDC downloads failed - run again")


def current_smoker(smq020: pd.Series, smq040: pd.Series) -> pd.Series:
    """1 = smokes now (SMQ040 every day / some days), 0 = never smoked 100 cigarettes or not smoking now, NaN = unknown."""
    out = pd.Series(np.nan, index=smq020.index, dtype=float)
    out[(smq040 == 3) | (smq020 == 2)] = 0.0
    out[smq040.isin([1, 2])] = 1.0
    return out


def add_current_smoking(df: pd.DataFrame, raw: Path = RAW) -> pd.DataFrame:
    """The project's SMOKER is 'ever smoked'; the risk scores need CURRENT smoking, read from the already downloaded SMQ files."""
    parts = []
    for letter in nhanes.CYCLES:
        smq = pd.read_sas(raw / f"SMQ_{letter}.xpt", format="xport")
        for c in ("SMQ020", "SMQ040"):
            if c not in smq.columns:
                smq[c] = np.nan
        parts.append(smq[["SEQN", "SMQ020", "SMQ040"]].drop_duplicates("SEQN"))
    s = pd.concat(parts, ignore_index=True).drop_duplicates("SEQN")
    s["CURRENT_SMOKER"] = current_smoker(s["SMQ020"], s["SMQ040"])
    return df.merge(s[["SEQN", "CURRENT_SMOKER"]], on="SEQN", how="left")


# ------------------------------------------------------------------------------------------------ clinical risk scores
# Pooled Cohort Equations (Goff 2013, ACC/AHA). Coefficients read from the open-source R package bcjaeger/PooledCohort (R/predict_risk.R);
# the unit tests reproduce that package's worked examples. Keys: (sex, race).
_PCE_KEYS = ("mean", "s0", "ln_age", "ln_age_sq", "ln_tc", "ln_age_tc", "ln_hdl", "ln_age_hdl", "ln_sbp_t", "ln_age_sbp_t",
             "ln_sbp_u", "ln_age_sbp_u", "smoker", "ln_age_smoker", "diabetes")
PCE_COEF: dict[tuple[str, str], dict[str, float]] = {
    ("female", "black"): dict(zip(_PCE_KEYS, (86.6081, 0.95334, 17.1141, 0, 0.9396, 0, -18.9196, 4.4748, 29.2907, -6.4321,
                                              27.8197, -6.0873, 0.6908, 0, 0.8738), strict=True)),
    ("female", "white"): dict(zip(_PCE_KEYS, (-29.1817, 0.96652, -29.799, 4.884, 13.54, -3.114, -13.578, 3.149, 2.019, 0,
                                              1.957, 0, 7.574, -1.665, 0.661), strict=True)),
    ("male", "black"): dict(zip(_PCE_KEYS, (19.5425, 0.89536, 2.469, 0, 0.302, 0, -0.307, 0, 1.916, 0,
                                            1.809, 0, 0.549, 0, 0.645), strict=True)),
    ("male", "white"): dict(zip(_PCE_KEYS, (61.1816, 0.91436, 12.344, 0, 11.853, -2.664, -7.99, 1.769, 1.797, 0,
                                            1.764, 0, 7.837, -1.795, 0.658), strict=True)),
}
# Framingham general CVD 2008 (D'Agostino). Coefficients read from a calculator mirror (MSD Manual / EBMcalc), NOT from the paper's table,
# and no worked example was available to test against. Risk = 1 - s0 ** exp(sum - mean).
FRAMINGHAM_COEF: dict[str, dict[str, float]] = {
    "female": {"ln_age": 2.32888, "ln_tc": 1.20904, "ln_hdl": -0.70833, "sbp_u": 2.76157, "sbp_t": 2.82263, "smoker": 0.52873,
               "diabetes": 0.69154, "mean": 26.1931, "s0": 0.95012},
    "male": {"ln_age": 3.06117, "ln_tc": 1.12370, "ln_hdl": -0.93263, "sbp_u": 1.93303, "sbp_t": 1.99881, "smoker": 0.65451,
             "diabetes": 0.57367, "mean": 23.9802, "s0": 0.88936},
}


def pce_ascvd_10y(age, male, black, tc, hdl, sbp, treated, smoker, diabetes) -> np.ndarray:
    """10-year ASCVD risk (0-1) from the 2013 Pooled Cohort Equations. cholesterol in mg/dL, sbp in mmHg; male/black bool; others 0/1."""
    age, tc, hdl, sbp = (np.asarray(v, float) for v in (age, tc, hdl, sbp))
    male, black = np.asarray(male, bool), np.asarray(black, bool)
    treated, smoker, diabetes = (np.asarray(v, float) for v in (treated, smoker, diabetes))
    out = np.full(age.shape, np.nan)
    for (sex, race), c in PCE_COEF.items():
        m = (male == (sex == "male")) & (black == (race == "black"))
        if not m.any():
            continue
        la, lt, lh, ls = np.log(age[m]), np.log(tc[m]), np.log(hdl[m]), np.log(sbp[m])
        tr, sm = treated[m], smoker[m]
        total = (c["ln_age"] * la + c["ln_age_sq"] * la**2 + c["ln_tc"] * lt + c["ln_age_tc"] * la * lt + c["ln_hdl"] * lh
                 + c["ln_age_hdl"] * la * lh + tr * (c["ln_sbp_t"] * ls + c["ln_age_sbp_t"] * la * ls)
                 + (1 - tr) * (c["ln_sbp_u"] * ls + c["ln_age_sbp_u"] * la * ls) + c["smoker"] * sm + c["ln_age_smoker"] * la * sm
                 + c["diabetes"] * diabetes[m])
        out[m] = 1.0 - c["s0"] ** np.exp(total - c["mean"])
    return out


def framingham_cvd_10y(age, male, tc, hdl, sbp, treated, smoker, diabetes) -> np.ndarray:
    """10-year general CVD risk (0-1), Framingham 2008 (D'Agostino)."""
    age, tc, hdl, sbp = (np.asarray(v, float) for v in (age, tc, hdl, sbp))
    male = np.asarray(male, bool)
    treated, smoker, diabetes = (np.asarray(v, float) for v in (treated, smoker, diabetes))
    out = np.full(age.shape, np.nan)
    for sex, c in FRAMINGHAM_COEF.items():
        m = male == (sex == "male")
        if not m.any():
            continue
        total = (c["ln_age"] * np.log(age[m]) + c["ln_tc"] * np.log(tc[m]) + c["ln_hdl"] * np.log(hdl[m])
                 + np.log(sbp[m]) * np.where(treated[m] > 0, c["sbp_t"], c["sbp_u"]) + c["smoker"] * smoker[m] + c["diabetes"] * diabetes[m])
        out[m] = 1.0 - c["s0"] ** np.exp(total - c["mean"])
    return out


def score_table(df: pd.DataFrame) -> pd.DataFrame:
    """Risk-score inputs and both scores for every row, NaN where a score is not defined (missing input or outside its age range)."""
    d = pd.DataFrame({
        "age": df["RIDAGEYR"].to_numpy(float), "male": (df["SEX_MALE"] == 1).to_numpy(), "black": (df["RIDRETH1"] == 4).to_numpy(),
        "tc": df["LBXTC"].to_numpy(float), "hdl": df["LBDHDD"].to_numpy(float), "sbp": df["SBP_MEAN"].to_numpy(float),
        "treated": (df["BPQ040A"] == 1).to_numpy(float), "diabetes": (df["DIQ010"] == 1).to_numpy(float),
        "smoker": df["CURRENT_SMOKER"].to_numpy(float),
    }, index=df.index)
    complete = d[["age", "tc", "hdl", "sbp", "smoker"]].notna().all(axis=1)
    pce_ok = complete & d["age"].between(40, 79) & d["tc"].between(130, 320) & d["sbp"].between(90, 200)
    fra_ok = complete & d["age"].between(30, 74)
    d["pce"], d["framingham"] = np.nan, np.nan
    if pce_ok.any():
        s = d[pce_ok]
        d.loc[pce_ok, "pce"] = pce_ascvd_10y(s.age, s.male, s.black, s.tc, s.hdl, s.sbp, s.treated, s.smoker, s.diabetes)
    if fra_ok.any():
        s = d[fra_ok]
        d.loc[fra_ok, "framingham"] = framingham_cvd_10y(s.age, s.male, s.tc, s.hdl, s.sbp, s.treated, s.smoker, s.diabetes)
    return d


# ------------------------------------------------------------------------------------------------ comparison models
def lr_factory() -> BaseEstimator:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))


def rf_factory() -> BaseEstimator:
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=300, min_samples_leaf=10, n_jobs=-1, random_state=SEED))


def lgbm_factory() -> BaseEstimator:
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                          subsample=0.8, colsample_bytree=0.8, random_state=SEED, verbose=-1, n_jobs=-1)


def cb_factory() -> BaseEstimator:
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, random_seed=SEED, verbose=False, allow_writing_files=False)


def mlp_factory() -> BaseEstimator:
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(128, 64, 32), early_stopping=True, validation_fraction=0.1, max_iter=200,
                                       random_state=SEED))


class _Prep:
    """Training-median fill + a missing-value flag for every column that has gaps + standardisation, for the neural models."""

    def fit(self, X: pd.DataFrame) -> _Prep:
        self.cols = list(X.columns)
        self.med = X.median().fillna(0.0)
        self.flags = [c for c in X.columns if X[c].isna().any()]
        z = self._raw(X)
        self.mu, self.sd = z.mean(axis=0), z.std(axis=0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.cols]
        return np.hstack([X.fillna(self.med).to_numpy(float), X[self.flags].isna().to_numpy(float)])

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return ((self._raw(X) - self.mu) / self.sd).astype(np.float32)


def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class _NNBase(ClassifierMixin, BaseEstimator):
    """sklearn-style wrapper: fit(DataFrame, y) / predict_proba -> (n, 2). Subclasses implement _fit_core and _predict_core."""

    def __init__(self, seed: int = SEED, quick: bool = False) -> None:
        self.seed, self.quick = seed, quick

    def fit(self, X, y):
        X, y = pd.DataFrame(X), np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        self.prep_ = _Prep().fit(X)
        np.random.seed(self.seed)
        self._fit_core(self.prep_.transform(X), y, X)
        return self

    def predict_proba(self, X):
        p = np.clip(np.asarray(self._predict_core(self.prep_.transform(pd.DataFrame(X)), pd.DataFrame(X)), float), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        # scikit-learn 1.9 checks that an estimator given to cross_val_predict has `predict`, not only `predict_proba`
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class RealMLPModel(_NNBase):
    def _fit_core(self, Z, y, X):
        from pytabkit import RealMLP_TD_Classifier
        kwargs = {"random_state": self.seed, "device": _device(), "verbosity": 0}
        if self.quick:
            kwargs["n_epochs"] = 3
        self.m_ = RealMLP_TD_Classifier(**kwargs).fit(Z, y)

    def _predict_core(self, Z, X):
        return self.m_.predict_proba(Z)[:, 1]


class TabNetModel(_NNBase):
    def _fit_core(self, Z, y, X):
        from pytorch_tabnet.tab_model import TabNetClassifier
        zt, zv, yt, yv = train_test_split(Z, y, test_size=NN_INNER_VALIDATION, stratify=y, random_state=self.seed)
        self.m_ = TabNetClassifier(seed=self.seed, verbose=0, device_name=_device())
        self.m_.fit(zt, yt, eval_set=[(zv, yv)], eval_metric=["auc"], max_epochs=3 if self.quick else 100, patience=10,
                    batch_size=1024, virtual_batch_size=128)

    def _predict_core(self, Z, X):
        return self.m_.predict_proba(Z)[:, 1]


class TabTransformerModel(_NNBase):
    """lucidrains `tab-transformer-pytorch` TabTransformer; RIDRETH1 and EDUCATION are the categorical columns, the rest numeric."""

    CATEGORICAL = (("RIDRETH1", 5), ("EDUCATION", 5))   # (column, number of levels); EDUCATION missing becomes an extra level

    def _split(self, Z: np.ndarray, X: pd.DataFrame):
        cat_cols = [(c, n) for c, n in self.CATEGORICAL if c in X.columns]
        codes = []
        for c, n in cat_cols:
            v = X[c].to_numpy(float)
            code = np.where(np.isnan(v), n, np.clip(v - 1, 0, n - 1)).astype(np.int64)
            codes.append(code)
        x_cat = np.stack(codes, axis=1) if codes else np.zeros((len(X), 0), dtype=np.int64)
        cat_idx = [list(X.columns).index(c) for c, _ in cat_cols]
        keep = [i for i in range(Z.shape[1]) if i not in cat_idx]
        return x_cat, Z[:, keep], [n + 1 for _, n in cat_cols]

    def _fit_core(self, Z, y, X):
        import torch
        from tab_transformer_pytorch import TabTransformer
        torch.manual_seed(self.seed)
        dev = _device()
        x_cat, x_num, levels = self._split(Z, X)
        self.levels_ = levels
        self.net_ = TabTransformer(categories=tuple(levels), num_continuous=x_num.shape[1], dim=32, depth=3, heads=4, dim_out=1,
                                   attn_dropout=0.1, ff_dropout=0.1, mlp_hidden_mults=(4, 2), mlp_act=torch.nn.ReLU()).to(dev)
        idx_t, idx_v = train_test_split(np.arange(len(y)), test_size=NN_INNER_VALIDATION, stratify=y, random_state=self.seed)
        t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=dev)
        opt = torch.optim.AdamW(self.net_.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        best, best_state, bad = -1.0, None, 0
        gen = np.random.default_rng(self.seed)
        for _epoch in range(2 if self.quick else 60):
            self.net_.train()
            for b in np.array_split(gen.permutation(idx_t), max(1, len(idx_t) // 512)):
                opt.zero_grad()
                logit = self.net_(t(x_cat[b], torch.long), t(x_num[b], torch.float32)).squeeze(-1)
                loss_fn(logit, t(y[b], torch.float32)).backward()
                opt.step()
            auc = roc_auc_score(y[idx_v], self._score(x_cat[idx_v], x_num[idx_v]))
            if auc > best:
                best, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= 8:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)

    def _score(self, x_cat: np.ndarray, x_num: np.ndarray) -> np.ndarray:
        import torch
        dev = next(self.net_.parameters()).device
        self.net_.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x_num), 4096):
                logit = self.net_(torch.as_tensor(x_cat[i:i + 4096], dtype=torch.long, device=dev),
                                  torch.as_tensor(x_num[i:i + 4096], dtype=torch.float32, device=dev)).squeeze(-1)
                out.append(torch.sigmoid(logit).cpu().numpy())
        return np.concatenate(out)

    def _predict_core(self, Z, X):
        x_cat, x_num, _ = self._split(Z, X)
        return self._score(x_cat, x_num)


class TabPFNModel(_NNBase):
    """TabPFN is limited in training rows: a stratified random subsample of at most TABPFN_MAX_ROWS rows is used, and the output says so."""

    def _fit_core(self, Z, y, X):
        from tabpfn import TabPFNClassifier
        if len(y) > TABPFN_MAX_ROWS:
            Z, _, y, _ = train_test_split(Z, y, train_size=TABPFN_MAX_ROWS, stratify=y, random_state=self.seed)
        self.m_ = TabPFNClassifier(random_state=self.seed).fit(Z, y)

    def _predict_core(self, Z, X):
        return self.m_.predict_proba(Z)[:, 1]


def build_specs(params: dict, quick: bool) -> dict[str, tuple]:
    """key -> (model constructor, number of calibration folds). Imports of optional libraries happen inside the factories."""
    xgb = xgb_factory(params)
    nn = {"seed": SEED, "quick": quick}
    simple = {t: ["RIDAGEYR", "SEX_MALE", "BMXBMI"] for t in TARGETS}
    return {
        "logistic_regression": (lambda: IndependentModel(lr_factory, "strict", calibrate=False), 5),
        "random_forest": (lambda: IndependentModel(rf_factory, "strict"), 5),
        "lightgbm": (lambda: IndependentModel(lgbm_factory, "strict"), 5),
        "catboost": (lambda: IndependentModel(cb_factory, "strict"), 5),
        "xgboost_independent": (lambda: IndependentModel(xgb, "strict"), 5),
        "xgboost_cascade": (lambda: CascadeModel(xgb, "strict"), 5),
        "age_sex_bmi": (lambda: IndependentModel(lr_factory, "strict", calibrate=False, columns_override=simple), 5),
        "mlp": (lambda: IndependentModel(mlp_factory, "strict"), 3),
        "realmlp": (lambda: IndependentModel(lambda: RealMLPModel(**nn), "strict"), 3),
        "tabnet": (lambda: IndependentModel(lambda: TabNetModel(**nn), "strict"), 3),
        "tabtransformer": (lambda: IndependentModel(lambda: TabTransformerModel(**nn), "strict"), 3),
        "tabpfn": (lambda: IndependentModel(lambda: TabPFNModel(**nn), "strict"), 3),
    }


@contextlib.contextmanager
def calibration_folds(n: int):
    """The repository reads its fold count from a module constant; set it for one model and put it back."""
    old = cascade_mod.N_FOLDS
    cascade_mod.N_FOLDS = n  # type: ignore[misc,assignment]  # pyright: ignore[reportAttributeAccessIssue]
    try:
        yield
    finally:
        cascade_mod.N_FOLDS = old  # type: ignore[misc,assignment]  # pyright: ignore[reportAttributeAccessIssue]


# ------------------------------------------------------------------------------------------------ scoring
def paired_difference(a: np.ndarray, b: np.ndarray, point: float) -> dict:
    d = a - b
    return {"difference": float(point), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "share_resamples_not_better": float((d <= 0).mean())}


def label_scores(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), "ece": float(expected_calibration_error(y, p))}


def macro_auroc(y: np.ndarray, p: np.ndarray, idx: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[idx, j], p[idx, j]) for j in range(y.shape[1])]))


def score_models(preds: dict[str, pd.DataFrame], Y: pd.DataFrame, boot: int, status: dict[str, str]) -> dict:
    y = Y[list(TARGETS)].to_numpy()
    rng = np.random.default_rng(SEED)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
    everyone = np.arange(len(y))
    boots, out = {}, {}
    for key, P in preds.items():
        p = P[list(TARGETS)].to_numpy()
        boots[key] = np.array([macro_auroc(y, p, d) for d in draws])
        per = {t: label_scores(y[:, j], p[:, j]) for j, t in enumerate(TARGETS)}
        out[key] = {"label": MODEL_LABELS[key], "status": status.get(key, "ok"), "per_label": per,
                    "macro_auroc": macro_auroc(y, p, everyone), "macro_auroc_ci95": [float(np.percentile(boots[key], 2.5)),
                                                                                      float(np.percentile(boots[key], 97.5))],
                    **{f"macro_{m}": float(np.mean([per[t][m] for t in TARGETS])) for m in ("auprc", "brier", "ece")}}
    if "xgboost_cascade" in preds:
        ref = out["xgboost_cascade"]["macro_auroc"]
        for key in preds:
            if key != "xgboost_cascade":
                out[key]["cascade_minus_this"] = paired_difference(boots["xgboost_cascade"], boots[key], ref - out[key]["macro_auroc"])
    return out


def score_clinical(test: pd.DataFrame, preds: dict[str, pd.DataFrame], boot: int) -> dict:
    s = score_table(test)
    y_all = test["cvd"].astype(int).to_numpy()
    rng = np.random.default_rng(SEED + 1)
    out: dict = {}
    for name, label, lo, hi in (("pce", "Pooled Cohort Equations 2013 (10-year ASCVD)", 40, 79),
                                ("framingham", "Framingham 2008 general CVD (10-year)", 30, 74)):
        ok = s[name].notna().to_numpy()
        if ok.sum() < 50 or len(np.unique(y_all[ok])) < 2:
            out[name] = {"label": label, "status": f"not scored: only {int(ok.sum())} usable rows"}
            continue
        y, risk = y_all[ok], s.loc[ok, name].to_numpy()
        draws = [rng.integers(0, len(y), len(y)) for _ in range(boot)]
        row: dict = {"label": label, "age_range": [lo, hi], "n_rows": int(ok.sum()), "share_of_test": float(ok.mean()),
                     "cvd_prevalence": float(y.mean()), "status": "ok", "auroc": {}, "auroc_ci95": {}}
        series = {"score": risk}
        for key in ("xgboost_cascade", "xgboost_independent", "logistic_regression", "age_sex_bmi"):
            if key in preds:
                series[key] = preds[key]["cvd"].to_numpy()[ok]
        boot_auc = {}
        for k, v in series.items():
            row["auroc"][k] = float(roc_auc_score(y, v))
            boot_auc[k] = np.array([roc_auc_score(y[d], v[d]) for d in draws if len(np.unique(y[d])) == 2])
            row["auroc_ci95"][k] = [float(np.percentile(boot_auc[k], 2.5)), float(np.percentile(boot_auc[k], 97.5))]
        if "xgboost_cascade" in series:
            n = min(len(boot_auc["xgboost_cascade"]), len(boot_auc["score"]))
            row["cascade_minus_score"] = paired_difference(boot_auc["xgboost_cascade"][:n], boot_auc["score"][:n],
                                                           row["auroc"]["xgboost_cascade"] - row["auroc"]["score"])
        out[name] = row
    return out


# ------------------------------------------------------------------------------------------------ the "how we differ" table
def positioning_rows(ours: dict, n_adults: int, n_test: int, ran: list[str]) -> list[list[str]]:
    """Our cells come from reports/ (never typed); other papers' cells are what was read, with its source in brackets."""
    s, f = ours["strict"], ours["full"]
    ece = " / ".join(f"{s['per_label'][t]['ece']:.3f}" for t in TARGETS)
    new = [MODEL_LABELS[k] for k in ("mlp", "realmlp", "tabnet", "tabtransformer", "tabpfn") if k in ran]
    ours_baselines = (", ".join(new) + "; Pooled Cohort and Framingham 2008 scores" if new else "see the model table of this run")
    h = ["Aspect", "Triad (this work)", "CardioMeta (arXiv 2607.15721v2, full text read)",
         "MEDWACS (Eur J Public Health 2025, conference abstract only)", "Dinh et al. 2019 (BMC Med Inform Decis Mak, first part read)"]
    return [h,
            ["Diseases", "Diabetes, hypertension, CVD in one chain", "Diabetes, hypertension, CVD, joint multi-task",
             "Prediabetes or diabetes only", "Diabetes (and prediabetes) and CVD, separate models"],
            ["Data", f"NHANES 2005-2018, {n_adults:,} adults; train 2005-2016, test 2017-18 (n={n_test:,})",
             "NHANES 2011-2018 development (18,742); 'temporal' test 2017-Mar 2020 (8,914); MIMIC-IV (42,386) [Table 1]",
             "NHANES 1988-2018 (17,458 for derivation); external NHANES 2021-23 (3,043) and Korea 2023 (5,492)",
             "NHANES 1999-2014 (diabetes), 2007-2014 (CVD, n=8,459)"],
            ["Task", "Current disease status (detection), not forecasting", "Current status ('screening-oriented'), not incident disease",
             "Prevalent vs incident: not stated", "Not stated (labels use same-survey answers and labs)"],
            ["Label leakage", (f"Label-defining measurements removed per disease (strict); full mode reported apart (diabetes "
                               f"{f['per_label']['diabetes']['auroc']:.2f} vs {s['per_label']['diabetes']['auroc']:.2f})"),
             "HbA1c, glucose, diabetes drugs / BP, BP drugs removed per head; 'full' only as sensitivity",
             "Not stated in the abstract", "'No-lab' and 'lab' models; whether glucose was removed from the lab models: not verified"],
            ["Model", "XGBoost classifier chain on a clinical graph (diabetes, hypertension -> CVD)",
             "Neural net: shared MLP encoder, gated heads, post-hoc calibration", "Ensemble of six models; best is a neural-network system (7 inputs)",
             "Logistic regression, SVM, random forest, XGBoost, weighted ensemble"],
            ["Testing", ("Later untouched cycle (2017-18), then pre-written protocols: NHANES 2021-23, NHANES 1999-2004, "
                         "Korea KNHANES 2019-2024 (reduced model)"),
             ("Temporal NHANES test whose release includes the 2017-18 cycle that is also in development data (handling not stated); "
              "MIMIC-IV hospital data, direct then fine-tuned"), "External: NHANES 2021-23 and Korea NHANES 2023", "10-fold cross-validation only"],
            ["Plan fixed before scoring", "Yes: written protocols committed first (paper/PROTOCOL_*.md)", "Not stated", "Not stated", "Not stated"],
            ["Headline AUROC", (f"Macro {s['multilabel']['macro_auroc']:.3f} (diabetes {s['per_label']['diabetes']['auroc']:.3f}, "
                                f"hypertension {s['per_label']['hypertension']['auroc']:.3f}, CVD {s['per_label']['cvd']['auroc']:.3f}), "
                                f"strict, 2017-18"), "Macro 0.839 (0.854 / 0.846 / 0.817), leakage-reduced temporal test [Tables 2-3]",
             "0.804 internal; 0.773 US and 0.780 Korea (external)", "Diabetes 0.862 and CVD 0.831 without lab data (abstract)"],
            ["Calibration", f"Isotonic on out-of-fold predictions; ECE {ece} (diabetes / hypertension / CVD)",
             "Post-hoc; ECE 0.024 macro (0.022 / 0.021 / 0.029) [Tables 2-3]", "'Robust calibration' stated, no numbers in the abstract", "Not stated"],
            ["Explanation", ("SHAP split into direct and through-another-disease effects; notes checked against the model output and a "
                             "guideline knowledge graph"), "SHAP bars for 7 feature groups; counterfactuals mentioned, none shown", "Not stated",
             "XGBoost feature importance"],
            ["Uncertainty / abstention", ("Conformal sets with abstention, re-weighted for population shift; coverage checked on later, "
                                          "earlier and Korean data"), "Bootstrap intervals; no abstention", "Intervals on AUROC only", "Not stated"],
            ["Neural and clinical-score baselines", ours_baselines,
             "TabNet, TabTransformer, RealMLP, MLP; '-style' Framingham / pooled-cohort / FINDRISC scores with no coefficients given",
             "Not stated in the text read", "Logistic regression, SVM, random forest, XGBoost; neural nets excluded as 'black box'"],
            ["Hospital (EHR) transfer", "Not attempted", "MIMIC-IV: 0.746 direct, 0.812 after fine-tuning [Table 5]", "Not stated", "Not stated"],
            ["Code and data", "Public GitHub repository; public CDC files", "Promised in the text; no link in the PDF",
             "Online tool mentioned; no link in the abstract", "Not stated in the part read"]]


def markdown_table(rows: list[list[str]]) -> list[str]:
    head, body = rows[0], rows[1:]
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in body]]


# ------------------------------------------------------------------------------------------------ printing
def print_models(res: dict) -> list[str]:
    out = [f"  {'model':34s}{'diabetes':>9s}{'hypert.':>9s}{'CVD':>7s}{'macro [95% CI]':>24s}{'cascade - model [95% CI]':>31s}{'ECE':>7s}{'fit s':>7s}"]
    for key, r in res.items():
        if r["status"] != "ok":
            out.append(f"  {MODEL_LABELS[key]:34s}NOT RUN: {r['status']}")
            continue
        pl = r["per_label"]
        lo, hi = r["macro_auroc_ci95"]
        d = r.get("cascade_minus_this")
        diff = f"{d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else "(reference)"
        out.append(f"  {r['label']:34s}{pl['diabetes']['auroc']:9.3f}{pl['hypertension']['auroc']:9.3f}{pl['cvd']['auroc']:7.3f}"
                   f"{r['macro_auroc']:8.3f} [{lo:.3f}, {hi:.3f}]{diff:>31s}{r['macro_ece']:7.3f}{r.get('fit_seconds', 0):7.0f}")
    return out


def print_clinical(res: dict) -> list[str]:
    out = []
    for r in res.values():
        if r["status"] != "ok":
            out.append(f"  {r['label']}: {r['status']}")
            continue
        a, ci, d = r["auroc"], r["auroc_ci95"], r.get("cascade_minus_score")
        out.append(f"  {r['label']}: ages {r['age_range'][0]}-{r['age_range'][1]}, {r['n_rows']:,} test rows "
                   f"({r['share_of_test']:.0%} of the test cycle), CVD prevalence {r['cvd_prevalence']:.1%}")
        for k, name in (("score", "the risk score"), ("xgboost_cascade", "cascade"), ("xgboost_independent", "independent XGBoost"),
                        ("logistic_regression", "logistic regression"), ("age_sex_bmi", "age + sex + BMI")):
            if k in a:
                out.append(f"      AUROC {name:22s}{a[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]")
        if d:
            out.append(f"      cascade minus score {d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    return out


# ------------------------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=None, help="subset of: " + ", ".join(MODEL_LABELS))
    parser.add_argument("--tabpfn", action="store_true", help="also run TabPFN (needs a GPU runtime; at most 10,000 training rows)")
    parser.add_argument("--no-install", action="store_true", help="do not pip-install missing libraries")
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--quick", action="store_true", help="tiny run to test the code; numbers are not for reporting")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    out = args.out or ROOT / "reports" / f"baselines_positioning_{started:%Y%m%d_%H%M%S}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists; refusing to overwrite (pass a new --out)")
    set_global_seed()
    logging.disable(logging.WARNING)
    ensure_nhanes()
    df = add_current_smoking(nhanes.build_dataset(RAW), RAW)
    train = df[df["CYCLE"] != nhanes.TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == nhanes.TEST_CYCLE].reset_index(drop=True)
    n_adults = len(df)
    if args.quick:
        train, test = train.sample(n=4000, random_state=SEED).reset_index(drop=True), test.sample(n=1500, random_state=SEED).reset_index(drop=True)
    Ytr, Yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    params = {k: v for k, v in json.loads((ROOT / "reports" / "best_params.json").read_text()).items() if k != "cv_macro_auroc"}
    wanted = args.models or (DEFAULT_MODELS + (["tabpfn"] if args.tabpfn else []))
    if "xgboost_cascade" not in wanted:
        wanted = ["xgboost_cascade", *wanted]
    specs = build_specs(params, args.quick)
    if _device() == "cpu" and not args.quick and {"realmlp", "tabnet", "tabtransformer", "tabpfn"} & set(wanted):
        print("WARNING: no GPU found. The neural models will take HOURS on a CPU. In Colab use Runtime > Change runtime type > T4 GPU, "
              "or pass --models with only the ones you need.", flush=True)
    preds: dict[str, pd.DataFrame] = {}
    status: dict[str, str] = {}
    seconds: dict[str, float] = {}
    for key in wanted:
        maker, folds = specs[key]
        print(f"fitting {MODEL_LABELS[key]} ...", flush=True)
        t0 = time.time()
        try:
            with calibration_folds(folds):
                model = maker().fit(train, Ytr)
            preds[key] = model.predict_proba(test)
            status[key] = "ok"
        except Exception as e:  # noqa: BLE001  (a missing or broken library must not stop the other models; it is reported)
            status[key] = f"{type(e).__name__}: {str(e)[:150]}"
            print(f"   NOT RUN: {status[key]}", flush=True)
        seconds[key] = time.time() - t0
        print(f"   {seconds[key]:.0f} s", flush=True)
    boot = 30 if args.quick else args.boot
    print("scoring ...", flush=True)
    res = score_models(preds, Yte, boot, status)
    for key in wanted:
        if key not in res:
            res[key] = {"label": MODEL_LABELS[key], "status": status[key]}
        res[key]["fit_seconds"] = seconds[key]
    clinical = score_clinical(test, preds, boot)
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))["modes"]
    ours = {"strict": metrics["strict"]["xgboost_cascade"], "full": metrics["full"]["xgboost_cascade"]}
    table = positioning_rows(ours, n_adults, len(test), [k for k in preds if k in MODEL_LABELS])
    versions = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                "xgboost": xgboost.__version__, "device": _device()}
    for lib in ("torch", "pytabkit", "pytorch_tabnet", "tab_transformer_pytorch", "tabpfn", "catboost", "lightgbm"):
        with contextlib.suppress(Exception):
            versions[lib] = __import__(lib).__version__
    report = {"run_at": started.isoformat(timespec="seconds"), "quick_mode": args.quick, "protocol": "paper/PROTOCOL_NEURAL_AND_CLINICAL_BASELINES.md",
              "n_train": len(train), "n_test": len(test), "resamples": boot, "environment": versions, "installs": INSTALL_STATUS,
              "models": res, "clinical_scores": clinical, "positioning": table, "positioning_markdown": markdown_table(table)}
    lines = ["=== PASTE FROM HERE ===", f"environment: {versions}", f"installs: {INSTALL_STATUS}"]
    if args.quick:
        lines.append("QUICK MODE: tiny run to test the code. Do NOT report these numbers.")
    lines += ["", f"[1] ALL MODELS, strict mode, NHANES 2017-18 test ({len(test):,} adults, {boot} resamples), AUROC",
              "    'cascade - model' = macro AUROC difference, same resamples; an interval above 0 means the cascade is better.",
              "    Neural models are NOT tuned (XGBoost was); fit s = seconds including out-of-fold calibration.", *print_models(res), "",
              "[2] CLINICAL RISK SCORES for CVD, on the rows where each score is defined (cascade scored on the same rows)",
              "    Both scores forecast 10-year events; the label is current disease, so this is a ranking comparison only.", *print_clinical(clinical),
              "", "[3] HOW THIS WORK DIFFERS FROM EARLIER WORK (Markdown; paste into the paper's notes)", *markdown_table(table),
              "", "    Triad is still behind on: no hospital (EHR) data transfer; neural models untuned; one training seed each.",
              "=== PASTE TO HERE ==="]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print("\n".join(lines))
    print(f"\n(full details written to {out})")
    with contextlib.suppress(Exception):
        from google.colab import files  # type: ignore[import-not-found]
        files.download(str(out))


if __name__ == "__main__":
    main()
