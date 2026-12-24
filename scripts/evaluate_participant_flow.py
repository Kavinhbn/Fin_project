"""Participant flow for the NHANES training (2005-2016) and test (2017-2018) cycles (TRIPOD+AI item 20a).

Counts the adults aged 20 and above in the downloaded files and how many were left out because a label
(diabetes, hypertension or cardiovascular disease) could not be decided, the only exclusion in
data_preprocessing.nhanes.build_dataset. No model is fitted and nothing is scored.

    .venv\\Scripts\\python scripts/evaluate_participant_flow.py [--out reports/participant_flow.json]
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap  # noqa: F401  (puts the repo root on sys.path)

from data_preprocessing import labels, nhanes

SETS = {"Training 2005-2016": list("DEFGHI"), "Test 2017-2018": ["J"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("reports/participant_flow.json"))
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    raw = nhanes.load_all()
    adults = raw[raw["RIDAGEYR"] >= nhanes.MIN_AGE].reset_index(drop=True)
    bp = labels.mean_blood_pressure(adults)
    undecided = {
        "diabetes": labels.define_diabetes(bp).isna(),
        "hypertension": labels.define_hypertension(bp, 140, 90).isna(),
        "cvd": labels.define_cvd(bp).isna(),
    }
    out: dict[str, object] = {"run_at": datetime.now(UTC).isoformat(timespec="seconds"),
                              "rule": "adults aged 20+; left out if any of the three labels is undecided", "sets": {}}
    for name, cycles in SETS.items():
        in_set = adults["CYCLE"].isin(cycles)
        any_undecided = in_set & (undecided["diabetes"] | undecided["hypertension"] | undecided["cvd"])
        out["sets"][name] = {  # type: ignore[index]
            "persons_in_files": int(raw["CYCLE"].isin(cycles).sum()),
            "adults_20_plus": int(in_set.sum()),
            "left_out_label_undecided": int(any_undecided.sum()),
            "kept": int(in_set.sum() - any_undecided.sum()),
            "undecided_by_label": {k: int((in_set & v).sum()) for k, v in undecided.items()},
        }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
