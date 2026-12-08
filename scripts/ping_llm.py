r"""Quick diagnostic for an LLM provider: is the key accepted, how long does a tiny call take, and
how long does one real note take? Prints timings and a short reply preview, never the key.

Usage: .venv\Scripts\python scripts\ping_llm.py --provider nvidia [--timeout 120]
Reads NVIDIA_API_KEY / NVIDIA_MODEL / NVIDIA_ENABLE_THINKING / GROQ_API_KEY from .env.
"""
from __future__ import annotations

import argparse
import os
import random
import time

import _bootstrap  # noqa: F401  (repo root on sys.path)
import httpx
from _eval_common import build_assessment, load_model, random_patient
from dotenv import load_dotenv

from llm.groq_writer import GroqNoteWriter
from llm.nvidia_writer import DEFAULT_BASE_URL, DEFAULT_MODEL, NvidiaNoteWriter, parse_thinking

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["groq", "nvidia"], default="nvidia")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    if args.provider == "nvidia":
        key = os.environ.get("NVIDIA_API_KEY", "")
        model = os.environ.get("NVIDIA_MODEL", DEFAULT_MODEL)
        base = os.environ.get("NVIDIA_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        thinking = parse_thinking(os.environ.get("NVIDIA_ENABLE_THINKING", ""))
        if not key:
            raise SystemExit("NVIDIA_API_KEY is not set")
        print(f"provider=nvidia model={model} enable_thinking={thinking if thinking is not None else 'provider default'}")
        body: dict[str, object] = {"model": model, "temperature": 0, "max_tokens": 64,
                                   "messages": [{"role": "user", "content": 'Reply with exactly: {"ok": true}'}]}
        if thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        t0 = time.monotonic()
        try:
            r = httpx.post(f"{base}/chat/completions", headers={"Authorization": f"Bearer {key}"},
                           json=body, timeout=args.timeout)
            print(f"[1] tiny call: HTTP {r.status_code} in {time.monotonic() - t0:.1f}s")
            print(f"    reply preview: {r.text[:300]!r}")
        except Exception as exc:  # noqa: BLE001 - diagnostic: report whatever went wrong
            print(f"[1] tiny call FAILED after {time.monotonic() - t0:.1f}s: {type(exc).__name__}: {exc}")
            return
        writer: GroqNoteWriter | NvidiaNoteWriter = NvidiaNoteWriter(
            api_key=key, model=model, base_url=base, timeout=args.timeout, enable_thinking=thinking)
    else:
        key = os.environ.get("GROQ_API_KEY", "")
        if not key:
            raise SystemExit("GROQ_API_KEY is not set")
        writer = GroqNoteWriter(api_key=key, model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
                                timeout=args.timeout)

    model_obj, _ = load_model()
    a = build_assessment(model_obj, "PING-1", random_patient(random.Random(1)), "strict")
    t0 = time.monotonic()
    try:
        claims, malformed = writer.write_with_diagnostics(a)
        print(f"[2] real note: {len(claims)} claims ({malformed} schema-invalid) in {time.monotonic() - t0:.1f}s")
    except Exception as exc:  # noqa: BLE001
        print(f"[2] real note FAILED after {time.monotonic() - t0:.1f}s: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
