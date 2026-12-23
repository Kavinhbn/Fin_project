r"""Table 1 (TRIPOD+AI item 20b): participant characteristics for training (2005-2016), test (2017-18) and the 2021-23 set.

Descriptive only (unweighted, as analysed). Writes reports/table1.json and paper/tables/table1.md. Lab values are on the analysis scale
(2017-18 and 2021-23 converted to the earlier analyzer scale, as in the model).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_untouched_cycle as euc

ROOT = euc.ROOT
import numpy as np
import pandas as pd

from common.config import EDUCATION_OPTIONS, RACE_ETHNICITY_OPTIONS

CONT_MEAN = {"RIDAGEYR": "Age, years", "BMXBMI": "BMI, kg/m²", "SBP_MEAN": "Systolic BP, mmHg", "DBP_MEAN": "Diastolic BP, mmHg",
             "LBXTC": "Total cholesterol, mg/dL", "LBDHDD": "HDL cholesterol, mg/dL"}
CONT_MEDIAN = {"LBXGH": "HbA1c, %", "LBXGLU": "Fasting glucose, mg/dL", "LBDLDL": "LDL cholesterol, mg/dL", "LBXTR": "Triglycerides, mg/dL",
               "INCOME_RATIO": "Income-to-poverty ratio", "LBXSCR": "Creatinine, mg/dL", "ACR": "Urine albumin/creatinine, mg/g"}
BINARY = {"SEX_MALE": "Male", "SMOKER": "Ever smoked (100+ cigarettes)", "VIGOROUS_ACTIVITY": "Vigorous work activity",
          "FAM_HEART_ATTACK": "Relative had heart attack", "FAM_DIABETES": "Relative has diabetes"}
OUTCOMES = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "Cardiovascular disease"}
INPUTS_FOR_MISSING = ["SBP_MEAN", "LBXGH", "LBXGLU", "LBXTC", "LBDLDL", "LBXTR", "SMOKER", "INCOME_RATIO", "VIGOROUS_ACTIVITY",
                      "FAM_HEART_ATTACK", "LBXSCR", "LBXWBCSI", "ACR"]


def describe(df: pd.DataFrame) -> dict[str, str]:
    row: dict[str, str] = {"N": f"{len(df):,}"}
    for c, name in CONT_MEAN.items():
        s = df[c].dropna()
        row[name + ", mean (SD)"] = f"{s.mean():.1f} ({s.std():.1f})"
    for c, name in CONT_MEDIAN.items():
        s = df[c].dropna()
        row[name + ", median (IQR)"] = f"{s.median():.2f} ({s.quantile(.25):.2f}-{s.quantile(.75):.2f})" if len(s) else "not measured"
    for c, name in BINARY.items():
        s = df[c].dropna()
        row[name + ", %"] = f"{100 * s.mean():.1f}" if len(s) else "not asked"
    for k, name in RACE_ETHNICITY_OPTIONS.items():
        row[f"Race/ethnicity: {name}, %"] = f"{100 * (df['RIDRETH1'] == k).mean():.1f}"
    edu = df["EDUCATION"].dropna()
    for k, name in EDUCATION_OPTIONS.items():
        row[f"Education: {name}, %"] = f"{100 * (edu == k).mean():.1f}"
    for c, name in OUTCOMES.items():
        row[f"{name}, n (%)"] = f"{int(df[c].sum()):,} ({100 * df[c].mean():.1f})"
    for c in INPUTS_FOR_MISSING:
        row[f"Missing: {c}, %"] = f"{100 * df[c].isna().mean():.1f}"
    return row


def main() -> None:
    logging.disable(logging.WARNING)
    df = euc.build_reference_dataset()
    L = euc.build_l_dataset(euc.RAW_L)
    cols = {"Training 2005-2016": df[df["CYCLE"] != "J"], "Test 2017-18": df[df["CYCLE"] == "J"], "Later set 2021-23": L}
    table = {name: describe(part) for name, part in cols.items()}
    rows = list(next(iter(table.values())).keys())
    md = ["| Characteristic | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    md += [f"| {r} | " + " | ".join(table[c].get(r, "") for c in cols) + " |" for r in rows]
    (ROOT / "reports" / "table1.json").write_text(json.dumps(table, indent=1, ensure_ascii=False), encoding="utf-8")
    (ROOT / "paper" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "paper" / "tables" / "table1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
