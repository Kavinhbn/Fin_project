"""Load and merge NHANES 2005-2018 SAS transport (.xpt) files into one adult table.

Files are downloaded from CDC (public, de-identified) into `data/raw` by
`scripts/download_nhanes.py`. Column names were checked against the downloaded files.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from data_preprocessing.labels import build_labels

log = logging.getLogger(__name__)

# Cycle letter -> years. Cycle J (2017-2018) is held out as the temporal test set.
CYCLES: dict[str, str] = {
    "D": "2005-2006", "E": "2007-2008", "F": "2009-2010", "G": "2011-2012",
    "H": "2013-2014", "I": "2015-2016", "J": "2017-2018",
}
TEST_CYCLE = "J"

# component file -> columns kept
COMPONENTS: dict[str, list[str]] = {
    "DEMO": ["SEQN", "RIAGENDR", "RIDAGEYR", "RIDRETH1", "DMDEDUC2", "INDFMPIR"],
    "BMX": ["SEQN", "BMXBMI"],
    "BPX": ["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4", "BPXPLS"],
    "GHB": ["SEQN", "LBXGH"],
    "GLU": ["SEQN", "LBXGLU"],
    "TCHOL": ["SEQN", "LBXTC"],
    "HDL": ["SEQN", "LBDHDD"],
    "TRIGLY": ["SEQN", "LBXTR", "LBDLDL"],
    "DIQ": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
    "BPQ": ["SEQN", "BPQ020", "BPQ040A"],
    "MCQ": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ300A", "MCQ300C"],
    "SMQ": ["SEQN", "SMQ020"],
    # PAQ605 (vigorous work activity) is absent in cycle D (2005-06, older questionnaire format); it becomes NaN
    # there via the `for missing in ...` fallback below, which the model handles. The alcohol question (ALQ101) is
    # no longer loaded: NHANES dropped it in 2017-18, so it could not be evaluated on the test cycle.
    "PAQ": ["SEQN", "PAQ605"],
    # Added with the extended input set (family history above, pulse in BPX). The routine blood-chemistry
    # panel also contains serum glucose (LBXSGL); it is deliberately NOT kept, because glucose defines the
    # diabetes label. URDACT (urine albumin/creatinine ratio) is absent in cycles D and E, which only
    # publish the two raw measurements URXUMA and URXUCR; recode() derives the ratio from them.
    "BIOPRO": ["SEQN", "LBXSCR", "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU"],
    "CBC": ["SEQN", "LBXWBCSI", "LBXHGB", "LBXPLTSI", "LBXRDW"],
    "ALB_CR": ["SEQN", "URDACT", "URXUMA", "URXUCR"],
}
MIN_AGE = 20  # the MCQ heart-disease questions are asked of adults 20+

# Instrument change in the 2017-2018 cycle. CDC's NHANES documentation for the Standard Biochemistry Profile
# (BIOPRO_J, "regression equations to compare 2017-2018 and 2015-2016 data") reports a bridging study: 2017-2018
# values come from a Roche Cobas 6000, earlier cycles from a Beckman DxC. CDC recommends its "backward equation"
# (value on the earlier scale = slope x Cobas value + intercept) whenever 2017-2018 is combined with earlier cycles.
# Without it, albumin and AST are about half an interquartile range lower in the test cycle than in training, and
# conformal coverage fell below target there. The blood count and urine tests had no method change, and serum
# glucose (the one analyte CDC marks "adjustment not recommended" that we would have used) is not an input.
# Values passed to the API are assumed to be on the earlier, standard clinical-laboratory scale.
COBAS_TO_EARLIER: dict[str, tuple[float, float]] = {  # column -> (slope, intercept)
    "LBXSAL": (1.044, 0.01128), "LBXSASSI": (1.018, 3.762), "LBXSATSI": (1.013, 2.688), "LBXSBU": (1.001, 0.4488),
    "LBXSCR": (1.051, -0.06945), "LBXSGTSI": (0.8042, 2.363), "LBXSUA": (0.9323, 0.2326),
}
INSTRUMENT_CHANGE_CYCLES = ("J",)


class MissingDataError(FileNotFoundError):
    """A required NHANES file is not present in the raw data directory."""


def load_cycle(letter: str, raw_dir: Path) -> pd.DataFrame:
    """Merge all components of one cycle on SEQN (left join from DEMO)."""
    if letter not in CYCLES:
        raise ValueError(f"unknown cycle {letter!r}; expected one of {sorted(CYCLES)}")
    merged: pd.DataFrame | None = None
    for comp, cols in COMPONENTS.items():
        path = raw_dir / f"{comp}_{letter}.xpt"
        if not path.exists():
            raise MissingDataError(f"{path} not found; run scripts/download_nhanes.py")
        df = pd.read_sas(path, format="xport")
        for missing in [c for c in cols if c not in df.columns]:
            log.warning("cycle %s: column %s missing in %s, filled with NaN", letter, missing, comp)
            df[missing] = np.nan
        df = df[cols].drop_duplicates("SEQN")
        merged = df if merged is None else merged.merge(df, on="SEQN", how="left")
    if merged is None:
        raise ValueError("no components configured")
    merged["CYCLE"] = letter
    return merged


def load_all(raw_dir: Path = Path("data/raw"), cycles: list[str] | None = None) -> pd.DataFrame:
    """Load and concatenate the requested cycles (default all)."""
    frames = [load_cycle(c, raw_dir) for c in (cycles or list(CYCLES))]
    return pd.concat(frames, ignore_index=True)


def recode(df: pd.DataFrame) -> pd.DataFrame:
    """Recode survey answers to model-ready numeric features aligned with the API inputs."""
    out = df.copy()
    out["SEX_MALE"] = out["RIAGENDR"].map({1: 1.0, 2: 0.0})
    out["SMOKER"] = out["SMQ020"].map({1: 1.0, 2: 0.0})  # >=100 cigarettes in lifetime
    out["VIGOROUS_ACTIVITY"] = out["PAQ605"].map({1: 1.0, 2: 0.0})  # does vigorous work activity
    # DMDEDUC2: 1=<9th grade .. 5=college graduate+; 7/9=refused/don't know -> NaN
    out["EDUCATION"] = out["DMDEDUC2"].where(out["DMDEDUC2"].between(1, 5))
    out["INCOME_RATIO"] = out["INDFMPIR"]  # ratio of family income to the poverty line, capped at 5
    if "CYCLE" in out:  # put the 2017-2018 chemistry panel on the scale of the earlier cycles (see COBAS_TO_EARLIER)
        new_instrument = out["CYCLE"].isin(INSTRUMENT_CHANGE_CYCLES)
        for col, (slope, intercept) in COBAS_TO_EARLIER.items():
            if col in out:
                out.loc[new_instrument, col] = slope * out.loc[new_instrument, col] + intercept
    # Family history: MCQ300A/C, 1 = yes, 2 = no, 7/9 = refused / don't know -> NaN
    out["FAM_HEART_ATTACK"] = out["MCQ300A"].map({1: 1.0, 2: 0.0})
    out["FAM_DIABETES"] = out["MCQ300C"].map({1: 1.0, 2: 0.0})
    # Urine albumin/creatinine ratio (mg/g). NCHS publishes it from cycle F on; for cycles D-E it is
    # albumin (ug/mL) / creatinine (mg/dL) x 100, the same formula (checked: max difference 0.005 mg/g).
    derived = 100 * out["URXUMA"] / out["URXUCR"]
    out["ACR"] = out["URDACT"].fillna(derived.replace([np.inf, -np.inf], np.nan))
    return out


def build_dataset(raw_dir: Path = Path("data/raw"), sbp_cut: float = 140, dbp_cut: float = 90) -> pd.DataFrame:
    """Adults with all three labels determined, plus recoded features."""
    raw = load_all(raw_dir)
    raw = raw[raw["RIDAGEYR"] >= MIN_AGE]
    labelled = build_labels(raw.reset_index(drop=True), sbp_cut, dbp_cut)
    return recode(labelled)


def quality_report(df: pd.DataFrame) -> dict[str, object]:
    """Row counts, label prevalence and missingness for the data-quality report."""
    labels = ["diabetes", "hypertension", "cvd"]
    feats = ["RIDAGEYR", "SEX_MALE", "BMXBMI", "SBP_MEAN", "DBP_MEAN", "LBXGLU", "LBXGH", "LBXTC",
             "LBDHDD", "LBDLDL", "LBXTR", "SMOKER", "RIDRETH1", "EDUCATION", "INCOME_RATIO",
             "VIGOROUS_ACTIVITY", "FAM_HEART_ATTACK", "FAM_DIABETES", "BPXPLS", "LBXSCR",
             "LBXSUA", "LBXSATSI", "LBXSASSI", "LBXSGTSI", "LBXSAL", "LBXSBU", "LBXWBCSI", "LBXHGB",
             "LBXPLTSI", "LBXRDW", "ACR"]
    return {
        "rows": len(df),
        "per_cycle": df["CYCLE"].value_counts().sort_index().to_dict(),
        "prevalence": {k: round(float(df[k].mean()), 4) for k in labels},
        "comorbidity_counts": {
            "none": int((df[labels].sum(axis=1) == 0).sum()),
            "one": int((df[labels].sum(axis=1) == 1).sum()),
            "two": int((df[labels].sum(axis=1) == 2).sum()),
            "three": int((df[labels].sum(axis=1) == 3).sum()),
        },
        "missing_fraction": {c: round(float(df[c].isna().mean()), 3) for c in feats},
    }
