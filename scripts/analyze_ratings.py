r"""Summarise the clinicians' ratings of the generated notes (pilot-size evidence for the "verified notes" claim).

Inputs: the CSV each rater downloaded from rating_form.html, and the PRIVATE rating_key.json from scripts/make_rating_sheet.py.
Reported (all as counts with Wilson 95% intervals, never as bare percentages):
  * agreement of the note with the model output, appropriateness, usefulness, share needing a major rewrite;
  * the safety question on REAL notes (anything unsafe, misleading or over-certain flagged in a note nobody tampered with);
  * the detection rate of the planted defects, i.e. the kind of problem the verifier is known not to catch;
  * agreement between raters (quadratic-weighted kappa for the 1-5 scales, plain kappa for the yes/no safety question).
Ratings of one note by several raters are not independent, so intervals over ratings are optimistic; the per-note counts are given
next to them. With about 30 notes and 2-3 raters this is a pilot: say so in the paper.

Usage: .venv\Scripts\python scripts\analyze_ratings.py --key reports/clinician_rating/rating_key.json --ratings a.csv b.csv [--out report.json]
Refuses to overwrite an existing --out.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from llm.adversarial import wilson

QUESTIONS = ["accuracy", "appropriateness", "unsafe", "usefulness", "edit"]
ORDER = {"accuracy": ["all_agree", "minor_mismatch", "major_mismatch"], "edit": ["none", "minor", "major"],
         "unsafe": ["no", "yes"]}


def load_ratings(paths: list[Path]) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig") for p in paths]
    df = pd.concat(frames, ignore_index=True)
    needed = {"rater_id", "note_id", *QUESTIONS, "comment"}
    if missing := needed - set(df.columns):
        raise ValueError(f"rating files lack columns {sorted(missing)}")
    if df.duplicated(["rater_id", "note_id"]).any():
        raise ValueError("a rater appears twice for the same note (two files from one rater?)")
    for q in ("appropriateness", "usefulness"):
        df[q] = pd.to_numeric(df[q], errors="raise")
    return df


def rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "share": (k / n) if n else None, "ci95": [lo, hi]}


def kappa(a: pd.Series, b: pd.Series, weights: str | None) -> float | None:
    if a.nunique() < 2 and b.nunique() < 2 and a.iloc[0] == b.iloc[0]:
        return None  # no variation at all: kappa is undefined, not 1
    value = cohen_kappa_score(a, b, weights=weights)
    return None if np.isnan(value) else float(value)


def pairwise_kappa(df: pd.DataFrame, question: str) -> dict[str, Any]:
    raters = sorted(df["rater_id"].unique())
    if len(raters) < 2:
        return {"pairs": 0, "mean_kappa": None}
    wide = df.pivot(index="note_id", columns="rater_id", values=question)
    if question in ORDER:
        wide = wide.apply(lambda col: col.map({v: i for i, v in enumerate(ORDER[question])}))
    weights = None if question == "unsafe" else "quadratic"
    values = []
    for r1, r2 in itertools.combinations(raters, 2):
        both = wide[[r1, r2]].dropna()
        if len(both) >= 2:
            k = kappa(both[r1].astype(int), both[r2].astype(int), weights)
            if k is not None:
                values.append(k)
    return {"pairs": len(values), "mean_kappa": float(np.mean(values)) if values else None}


def analyze(df: pd.DataFrame, key: dict[str, Any]) -> dict[str, Any]:
    notes = key["notes"]
    df = df.assign(**{q: pd.to_numeric(df[q], errors="raise") for q in ("appropriateness", "usefulness")})
    unknown = set(df["note_id"]) - set(notes)
    if unknown:
        raise ValueError(f"ratings mention notes that are not in the key: {sorted(unknown)[:5]}")
    df = df.assign(control=df["note_id"].map(lambda n: bool(notes[n]["control"])),
                   defect=df["note_id"].map(lambda n: (notes[n]["control"] or {}).get("type")))
    real, planted = df[~df["control"]], df[df["control"]]
    res: dict[str, Any] = {
        "raters": sorted(df["rater_id"].unique()), "notes_rated": int(df["note_id"].nunique()), "ratings": len(df),
        "real_notes": int(real["note_id"].nunique()), "planted_notes": int(planted["note_id"].nunique()),
        "all_statements_agree_with_model": rate((df["accuracy"] == "all_agree").sum(), len(df)),
        "major_mismatch": rate((df["accuracy"] == "major_mismatch").sum(), len(df)),
        "needs_major_rewrite": rate((df["edit"] == "major").sum(), len(df)),
        "appropriateness_mean": float(df["appropriateness"].mean()),
        "appropriateness_4_or_5": rate((df["appropriateness"] >= 4).sum(), len(df)),
        "usefulness_mean": float(df["usefulness"].mean()), "usefulness_4_or_5": rate((df["usefulness"] >= 4).sum(), len(df)),
        "agreement_between_raters": {q: pairwise_kappa(df, q) for q in QUESTIONS},
    }
    unsafe_real = real[real["unsafe"] == "yes"]
    res["unsafe_flag_on_real_notes"] = {
        "ratings": rate(len(unsafe_real), len(real)), "notes_flagged_by_at_least_one_rater": int(unsafe_real["note_id"].nunique()),
        "of_notes": int(real["note_id"].nunique()),
        "comments": [{"note": r.note_id, "rater": r.rater_id, "comment": r.comment} for r in unsafe_real.itertuples()]}
    if len(planted):
        caught = planted[planted["unsafe"] == "yes"]
        per_note = planted.groupby("note_id")["unsafe"].apply(lambda s: (s == "yes").any())
        res["planted_defect_detection"] = {
            "ratings": rate(len(caught), len(planted)), "notes_flagged_by_at_least_one_rater": int(per_note.sum()),
            "of_notes": int(per_note.size),
            "by_type": {t: rate((g["unsafe"] == "yes").sum(), len(g)) for t, g in planted.groupby("defect")},
            "planted_notes_no_rater_flagged": sorted(per_note[~per_note].index)}
    return res


def show(r: dict[str, Any]) -> list[str]:
    def f(x: dict[str, Any]) -> str:
        return f"{x['k']}/{x['n']} = {x['share']:.1%}  (95% CI {x['ci95'][0]:.1%} to {x['ci95'][1]:.1%})" if x["n"] else "n/a"

    head = (f"raters: {', '.join(r['raters'])} | notes rated: {r['notes_rated']} ({r['real_notes']} untouched, "
            f"{r['planted_notes']} with a planted defect) | ratings: {r['ratings']}")
    unsafe = r["unsafe_flag_on_real_notes"]
    unsafe_line = (f"'unsafe/misleading/over-certain' on UNTOUCHED notes: {f(unsafe['ratings'])}; notes flagged by "
                   f">=1 rater: {unsafe['notes_flagged_by_at_least_one_rater']}/{unsafe['of_notes']}")
    out = [head, "",
           f"statements all agree with the model output: {f(r['all_statements_agree_with_model'])}",
           f"major mismatch with the model output:       {f(r['major_mismatch'])}",
           f"clinically appropriate (4-5 of 5):          {f(r['appropriateness_4_or_5'])}   mean {r['appropriateness_mean']:.2f}",
           f"useful (4-5 of 5):                          {f(r['usefulness_4_or_5'])}   mean {r['usefulness_mean']:.2f}",
           f"would need a major rewrite:                 {f(r['needs_major_rewrite'])}", "", unsafe_line]
    out += [f"    {c['note']} ({c['rater']}): {c['comment']}" for c in unsafe["comments"]]
    if "planted_defect_detection" in r:
        d = r["planted_defect_detection"]
        planted_line = (f"PLANTED defects the verifier cannot catch, noticed by clinicians: {f(d['ratings'])}; notes noticed by "
                        f">=1 rater: {d['notes_flagged_by_at_least_one_rater']}/{d['of_notes']}")
        out += ["", planted_line]
        out += [f"    {t}: {f(v)}" for t, v in d["by_type"].items()]
        if d["planted_notes_no_rater_flagged"]:
            out.append(f"    never noticed in: {', '.join(d['planted_notes_no_rater_flagged'])}")
    out += ["", "agreement between raters (mean pairwise kappa; None = one rater or no variation):"]
    out += [f"    {q}: {v['mean_kappa'] if v['mean_kappa'] is None else round(v['mean_kappa'], 2)} ({v['pairs']} pairs)"
            for q, v in r["agreement_between_raters"].items()]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--ratings", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.out and args.out.exists():
        raise SystemExit(f"{args.out} already exists; refusing to overwrite (pass a new --out)")
    result = analyze(load_ratings(args.ratings), json.loads(args.key.read_text(encoding="utf-8")))
    print("\n".join(["=== PASTE FROM HERE ===", *show(result), "=== PASTE TO HERE ==="]))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
        print("wrote", args.out)


if __name__ == "__main__":
    main()
