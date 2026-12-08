"""Measure what the claim verifier actually catches, using claims with a known defect.

reports/note_writer_eval.json showed Groq produced 0 flagged claims in 1970, which cannot say
whether the verifier works (it was never exercised). This script feeds the verifier claims built
to be wrong - see llm/adversarial.py for the defect classes and the in-scope / out-of-scope /
control split - against assessments from the real trained model, and reports catch rates with
95% Wilson intervals. Fully offline and deterministic: no Groq key or network needed.

Usage: .venv\\Scripts\\python scripts\\evaluate_verifier_catch.py [--n 100] [--out reports/verifier_catch.json]
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
from _eval_common import build_assessment, load_model, random_patient

from common.config import set_global_seed
from common.schemas import FeatureMode
from llm.adversarial import (
    RATE_LABEL,
    Outcome,
    feature_vocabulary,
    generate_probes,
    run_probe,
    summarize,
)

SEED = 20261111


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=100, help="synthetic patients per mode")
    parser.add_argument("--out", default="reports/verifier_catch.json")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --out <new path> or --overwrite.")

    set_global_seed(SEED)
    rng = random.Random(SEED)
    model, is_placeholder = load_model()
    print(f"Model: {model.version} ({'PLACEHOLDER - not a trained model' if is_placeholder else 'trained'})")

    modes: list[FeatureMode] = ["strict", "full"]
    assessments = [
        build_assessment(model, f"PROBE-{mode}-{i:03d}", random_patient(rng), mode)
        for mode in modes for i in range(args.n)
    ]
    vocab = feature_vocabulary(assessments)
    print(f"{len(assessments)} assessments, {len(vocab)} distinct driver features seen")

    outcomes: list[Outcome] = [run_probe(p) for a in assessments for p in generate_probes(a, rng, vocab)]
    summary = summarize(outcomes)

    result = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "model_version": model.version,
        "model_is_placeholder": is_placeholder,
        "n_assessments": len(assessments),
        "n_probes": len(outcomes),
        "caveat": ("Probes are synthetic defects written by the authors; rates describe these defect "
                   "classes only, not the defects an LLM would actually produce."),
        **summary,
    }
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{len(outcomes)} probes\n")
    for group in ("in_scope", "out_of_scope", "control"):
        g = summary["groups"][group]
        print(f"[{group}] {RATE_LABEL[group]} = {g[RATE_LABEL[group]]:.1%}  "
              f"(n={g['n']}, 95% CI {g['ci95'][0]:.1%}-{g['ci95'][1]:.1%})")
        for cat, c in summary["categories"].items():
            if c["group"] != group:
                continue
            print(f"    {cat:36s} {c[RATE_LABEL[group]]:6.1%}  (n={c['n']})")
            missed = c.get("examples_not_caught") or c.get("examples_wrongly_blocked")
            if missed and group != "out_of_scope":
                print(f"        e.g. {missed[:2]}")
        print()
    print(f"Full results written to {out_path}")


if __name__ == "__main__":
    main()
