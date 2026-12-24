"""Share of training adults (NHANES 2005-2016) with each disease, by ethnic group and by family income (TRIPOD+AI 3c).

Unweighted shares of the labels used by the model; descriptive only, no model is fitted or scored, the test cycle is
not read.

    .venv\\Scripts\\python scripts/evaluate_group_prevalence.py [--out reports/group_prevalence.json]
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap  # noqa: F401  (puts the repo root on sys.path)
import pandas as pd

from data_preprocessing import nhanes

ETHNICITY = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black",
             5: "Other or multiracial"}
TRAIN = list("DEFGHI")
DISEASES = ("diabetes", "hypertension", "cvd")


def shares(df: pd.DataFrame) -> dict[str, object]:
    return {"n": len(df), **{d: round(float(df[d].mean()), 4) for d in DISEASES}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("reports/group_prevalence.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    df = nhanes.build_dataset()
    df = df[df["CYCLE"].isin(TRAIN)]
    income = df["INCOME_RATIO"]
    out = {
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "set": "training cycles 2005-2016 (D-I), unweighted",
        "all": shares(df),
        "ethnicity": {name: shares(df[df["RIDRETH1"] == code]) for code, name in ETHNICITY.items()},
        "income": {
            "below the poverty line (ratio < 1)": shares(df[income < 1]),
            "1 to 4 times the poverty line": shares(df[(income >= 1) & (income < 4)]),
            "4 or more times the poverty line": shares(df[income >= 4]),
            "income not given": shares(df[income.isna()]),
        },
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
