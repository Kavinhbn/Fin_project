"""Empirical comparison of TemplateWriter vs GroqNoteWriter against the verifier.

Produces the evidence for a concrete, honest claim about the note-writer/verifier design:
how often an LLM-authored clinical claim fails verification against the model's own SHAP
output and the knowledge graph, versus a deterministic writer (which is true by construction
and should never be flagged). This is real measured data, not an assumption - see
reports/note_writer_eval.json after running.

Usage: .venv\\Scripts\\python scripts\\evaluate_note_writer.py [--n 40] [--mode strict|full|both]
       [--out reports/<new>.json] [--reasoning-effort low] [--pause 2]

Requires GROQ_API_KEY in the environment (loaded from .env) and a trained model under
models/artifacts/ (falls back to the placeholder heuristic model if absent - results are
still valid as a verifier-robustness measurement, since the writer never sees the model
internals directly, only the same per-patient output the API would hand it).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import _bootstrap  # noqa: F401  (repo root on sys.path)
from _eval_common import build_assessment, load_model, random_patient
from dotenv import load_dotenv

from common.config import set_global_seed
from common.schemas import Assessment, FeatureMode, FlaggedClaim
from llm.claim_diff import ClaimDiff, diff_claims
from llm.groq_writer import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT_S, GroqNoteWriter
from llm.note import Claim, NoteWriter, TemplateWriter, verify
from llm.nvidia_writer import DEFAULT_MODEL as NVIDIA_DEFAULT_MODEL
from llm.nvidia_writer import DEFAULT_TIMEOUT_S as NVIDIA_DEFAULT_TIMEOUT_S
from llm.nvidia_writer import NvidiaNoteWriter, parse_thinking

SEED = 20261111

load_dotenv()


@dataclass
class WriterRun:
    checked: int
    passed: int
    flagged: list[FlaggedClaim]
    latency_s: float
    malformed: int = 0
    error: str | None = None
    claims: list[Claim] = field(default_factory=list)


def run_template(writer: NoteWriter, a: Assessment) -> WriterRun:
    t0 = time.monotonic()
    claims: list[Claim] = writer.write(a)
    latency = time.monotonic() - t0
    _, result = verify(claims, a)
    return WriterRun(checked=result.checked, passed=result.passed, flagged=result.flagged, latency_s=latency,
                     claims=claims)


def run_groq(writer: GroqNoteWriter | NvidiaNoteWriter, a: Assessment) -> WriterRun:
    """Measures the LLM itself: uses write_with_diagnostics, which never falls back to
    TemplateWriter. A failed call is recorded as a writer failure and EXCLUDED from claim
    statistics - counting a silent fallback as the LLM's output would inflate the pass rate."""
    t0 = time.monotonic()
    try:
        claims, malformed = writer.write_with_diagnostics(a)
    except Exception as exc:  # noqa: BLE001 - record and continue; one bad call shouldn't kill the run
        return WriterRun(checked=0, passed=0, flagged=[], latency_s=time.monotonic() - t0,
                         error=f"{type(exc).__name__}: {exc}"[:200])
    latency = time.monotonic() - t0
    _, result = verify(claims, a)
    return WriterRun(checked=result.checked, passed=result.passed, flagged=result.flagged,
                     latency_s=latency, malformed=malformed, claims=claims)


def describe_key(key: tuple[str, str | None, str | None, str | None, str | None]) -> str:
    kind, disease, feature, direction, pathway = key
    return " ".join(str(x) for x in (kind, disease, feature, direction, pathway) if x)


@dataclass
class Summary:
    n: int
    writer: str
    total_checked: int = 0
    total_passed: int = 0
    total_flagged: int = 0
    total_malformed: int = 0
    errors: int = 0
    notes_with_any_flag: int = 0
    latencies: list[float] = field(default_factory=list)
    flag_reasons: dict[str, int] = field(default_factory=dict)
    # Completeness vs the template (structured claims only; see llm/claim_diff.py).
    structured_reference: int = 0
    structured_covered: int = 0
    notes_with_structured_omission: int = 0
    omitted_by_claim: Counter[str] = field(default_factory=Counter)
    extra_structured: int = 0
    duplicate_claims: int = 0
    advice_counts: Counter[int] = field(default_factory=Counter)

    def add_diff(self, diff: ClaimDiff) -> None:
        self.structured_reference += diff.reference_structured
        self.structured_covered += diff.covered
        if diff.omitted:
            self.notes_with_structured_omission += 1
        for key in diff.omitted:
            self.omitted_by_claim[describe_key(key)] += 1
        self.extra_structured += len(diff.extra)
        self.duplicate_claims += diff.duplicates
        self.advice_counts[diff.candidate_advice] += 1

    def add(self, run: WriterRun) -> None:
        if run.error:
            self.errors += 1
            return  # failed call: no claims were produced, so nothing to count as pass/fail
        self.total_checked += run.checked
        self.total_passed += run.passed
        self.total_flagged += len(run.flagged)
        self.total_malformed += run.malformed
        self.latencies.append(run.latency_s)
        if run.flagged:
            self.notes_with_any_flag += 1
        for f in run.flagged:
            key = f.reason.split(".")[0][:80]
            self.flag_reasons[key] = self.flag_reasons.get(key, 0) + 1

    def completeness_dict(self) -> dict:
        return {
            "structured_claims_expected": self.structured_reference,
            "structured_claims_covered": self.structured_covered,
            "structured_coverage": (round(self.structured_covered / self.structured_reference, 4)
                                    if self.structured_reference else None),
            "notes_with_structured_omission": self.notes_with_structured_omission,
            "omitted_claim_counts": dict(self.omitted_by_claim.most_common()),
            "extra_structured_claims_not_in_template": self.extra_structured,
            "duplicate_claims": self.duplicate_claims,
            "advice_claims_per_note": {str(k): v for k, v in sorted(self.advice_counts.items())},
        }

    def to_dict(self) -> dict:
        return {
            "writer": self.writer,
            "n_patients": self.n,
            "writer_failures_excluded_from_stats": self.errors,
            "successful_notes": self.n - self.errors,
            "notes_with_at_least_one_flagged_claim": self.notes_with_any_flag,
            "total_claims_checked": self.total_checked,
            "total_claims_passed": self.total_passed,
            "total_claims_flagged": self.total_flagged,
            "schema_invalid_claims_dropped_before_verification": self.total_malformed,
            "claim_pass_rate": round(self.total_passed / self.total_checked, 4) if self.total_checked else None,
            "latency_s": {
                "mean": round(statistics.mean(self.latencies), 3) if self.latencies else None,
                "p95": round(sorted(self.latencies)[int(len(self.latencies) * 0.95)], 3) if self.latencies else None,
            },
            "flag_reason_counts": dict(sorted(self.flag_reasons.items(), key=lambda kv: -kv[1])),
            "completeness": self.completeness_dict(),
        }


def claim_dict(c: Claim) -> dict:
    return c.model_dump(exclude_none=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=40, help="number of synthetic patients per mode")
    parser.add_argument("--mode", choices=["strict", "full", "both"], default="both")
    parser.add_argument("--provider", choices=["groq", "nvidia"], default="groq",
                        help="which LLM to evaluate (keys from GROQ_API_KEY / NVIDIA_API_KEY)")
    parser.add_argument("--timeout", type=float, default=None,
                        help="per-call timeout in seconds (default mirrors that provider's production default)")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES,
                        help="Groq SDK retries per call (default mirrors production)")
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None,
                        help="gpt-oss reasoning effort; omit to use the provider default")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="seconds to sleep between patients (eases free-tier tokens-per-minute 429s)")
    parser.add_argument("--out", default="reports/note_writer_eval.json")
    parser.add_argument("--overwrite", action="store_true", help="replace --out if it already exists")
    args = parser.parse_args()

    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"{out_path} already exists; pass --out <new path> (keeps the earlier run as a "
                         f"baseline) or --overwrite.")

    set_global_seed(SEED)
    rng = random.Random(SEED)

    model, is_placeholder = load_model()
    print(f"Model: {model.version} ({'PLACEHOLDER - not a trained model' if is_placeholder else 'trained'})")

    if args.provider == "nvidia":
        key = os.environ.get("NVIDIA_API_KEY", "")
        if not key:
            raise SystemExit("NVIDIA_API_KEY is not set (check .env) - this evaluation needs the real LLM writer.")
        groq_model = os.environ.get("NVIDIA_MODEL", NVIDIA_DEFAULT_MODEL)
        args.timeout = args.timeout or NVIDIA_DEFAULT_TIMEOUT_S
        json_mode = os.environ.get("NVIDIA_JSON_MODE", "1").strip().lower() not in ("0", "false", "no")
        groq_writer: GroqNoteWriter | NvidiaNoteWriter = NvidiaNoteWriter(
            api_key=key, model=groq_model, base_url=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            timeout=args.timeout, json_mode=json_mode,
            enable_thinking=parse_thinking(os.environ.get("NVIDIA_ENABLE_THINKING", "")))
        writer_label = f"NvidiaNoteWriter({groq_model})"
    else:
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise SystemExit("GROQ_API_KEY is not set (check .env) - this evaluation needs the real LLM writer.")
        groq_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
        args.timeout = args.timeout or DEFAULT_TIMEOUT_S
        groq_writer = GroqNoteWriter(api_key=key, model=groq_model, timeout=args.timeout,
                                     max_retries=args.max_retries, reasoning_effort=args.reasoning_effort)
        writer_label = f"GroqNoteWriter({groq_model})"
    template_writer = TemplateWriter()
    print(f"LLM config: provider={args.provider} model={groq_model} timeout={args.timeout}s "
          f"max_retries={args.max_retries if args.provider == 'groq' else 'n/a'} "
          f"reasoning_effort={(args.reasoning_effort or 'provider default') if args.provider == 'groq' else 'n/a'}")

    modes: list[FeatureMode] = ["strict", "full"] if args.mode == "both" else [args.mode]  # type: ignore[list-item]

    template_summary = Summary(n=0, writer="TemplateWriter")
    groq_summary = Summary(n=0, writer=writer_label)
    rows: list[dict] = []

    def write_result(complete: bool) -> None:
        # Written after every patient, not just at the end: a run takes 15+ minutes and an
        # interruption must not discard the calls already paid for.
        result = {
            "complete": complete,
            "run_at": datetime.now(timezone.utc).isoformat(),
            "seed": SEED,
            "model_version": model.version,
            "model_is_placeholder": is_placeholder,
            "provider": args.provider,
            "groq_model": groq_model,
            "groq_config": {"timeout_s": args.timeout, "max_retries": args.max_retries,
                            "reasoning_effort": args.reasoning_effort},
            "n_patients_per_mode": args.n,
            "modes": modes,
            "template_writer": template_summary.to_dict(),
            "groq_writer": groq_summary.to_dict(),
            "per_patient": rows,
        }
        out_path.parent.mkdir(exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    for mode in modes:
        for i in range(args.n):
            patient = random_patient(rng)
            pid = f"EVAL-{mode}-{i:03d}"
            a: Assessment = build_assessment(model, pid, patient, mode)

            t_run = run_template(template_writer, a)
            template_summary.n += 1
            template_summary.add(t_run)

            g_run = run_groq(groq_writer, a)
            groq_summary.n += 1
            groq_summary.add(g_run)

            diff = None if g_run.error else diff_claims(t_run.claims, g_run.claims)
            if diff is not None:
                groq_summary.add_diff(diff)

            rows.append({
                "id": pid, "mode": mode,
                "template": {"checked": t_run.checked, "passed": t_run.passed, "flagged": len(t_run.flagged)},
                "groq": {
                    "checked": g_run.checked, "passed": g_run.passed, "flagged": len(g_run.flagged),
                    "schema_invalid_dropped": g_run.malformed,
                    "latency_s": round(g_run.latency_s, 3),
                    "flag_reasons": [f.reason for f in g_run.flagged],
                    "error": g_run.error,
                    "claims": [claim_dict(c) for c in g_run.claims],
                    "omitted_structured": [describe_key(k) for k in diff.omitted] if diff else [],
                    "extra_structured": [describe_key(k) for k in diff.extra] if diff else [],
                    "advice_claims": diff.candidate_advice if diff else None,
                },
            })
            write_result(complete=False)

            groq_part = (f"{args.provider} FAILED ({g_run.error})" if g_run.error else
                         f"{args.provider} {g_run.passed}/{g_run.checked} verified "
                         f"({len(g_run.flagged)} flagged, {g_run.malformed} schema-invalid, "
                         f"{len(diff.omitted) if diff else 0} omitted, {g_run.latency_s:.2f}s)")
            print(f"  {pid}: template {t_run.passed}/{t_run.checked} verified | {groq_part}", flush=True)
            if args.pause:
                time.sleep(args.pause)

    write_result(complete=True)

    def rate(s: Summary) -> str:
        r = s.to_dict()["claim_pass_rate"]
        return f"{r:.1%}" if r is not None else "n/a (no successful notes)"

    ok = groq_summary.n - groq_summary.errors
    comp = groq_summary.completeness_dict()
    lat = sorted(groq_summary.latencies)
    print("\n=== Summary ===")
    print(f"TemplateWriter: {template_summary.total_passed}/{template_summary.total_checked} claims verified "
          f"({rate(template_summary)} pass rate)")
    print(f"GroqNoteWriter: {groq_summary.total_passed}/{groq_summary.total_checked} claims verified "
          f"({rate(groq_summary)} pass rate) over {ok}/{groq_summary.n} "
          f"successful notes; {groq_summary.errors} Groq calls failed (excluded, NOT counted as fallback output); "
          f"{groq_summary.total_malformed} schema-invalid claims dropped before verification")
    print(f"Notes with >=1 flagged claim: {groq_summary.notes_with_any_flag}/{ok}")
    print(f"Groq flag reasons (top): {list(groq_summary.flag_reasons.items())[:5]}")
    print(f"Completeness (structured claims: probability/driver/pathway): "
          f"{comp['structured_claims_covered']}/{comp['structured_claims_expected']} "
          f"covered, {comp['notes_with_structured_omission']} notes with an omission")
    print(f"  omitted: {comp['omitted_claim_counts']}")
    print(f"  advice claims per note (count: notes): {comp['advice_claims_per_note']}")
    if lat:
        over = sum(x > args.timeout for x in lat)
        print(f"Latency: median {statistics.median(lat):.1f}s, p95 {lat[int(len(lat) * 0.95)]:.1f}s, "
              f"max {lat[-1]:.1f}s; {over}/{len(lat)} over the {args.timeout:.0f}s timeout in use")
    print(f"\nFull results written to {out_path}")


if __name__ == "__main__":
    main()
