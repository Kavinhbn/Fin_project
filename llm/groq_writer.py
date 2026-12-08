"""LLM note-writer backed by Groq (OpenAI-compatible chat completions). Kept separate from
llm/note.py, which otherwise has zero network I/O.

Safety note: this writer does NOT need to self-verify. `build_note()` in llm/note.py always
runs `verify()` against the real Assessment/knowledge-graph regardless of which writer
produced the claims, so a hallucinated or malformed claim from Groq is dropped automatically
- the same safety net TemplateWriter relies on. This writer's only job is to produce
reasonable candidate claims and to never break note generation if Groq is slow or down.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from common.schemas import Assessment
from llm.note import Claim, NoteWriter, TemplateWriter
from llm.writer_common import SYSTEM_PROMPT, assessment_payload, parse_claims

log = logging.getLogger("llm.groq_writer")

# Measured (reports/note_writer_eval.json, 78 successful calls, gpt-oss-120b): median 11.6s, p95
# 30.6s, max 54.2s. The old 10s timeout would have silently fallen back to TemplateWriter on 68% of
# real requests. 45s covers all but the single slowest call of that sample.
DEFAULT_TIMEOUT_S = 45.0
# The Groq SDK's own default is 2 retries. Each retry re-waits a full timeout, so with a timeout
# this long the worst case before falling back would be ~3x. 0 keeps the worst case bounded at
# one timeout; the TemplateWriter fallback is the designed recovery path, not a retry loop.
DEFAULT_MAX_RETRIES = 0
REASONING_EFFORTS = ("low", "medium", "high")


class GroqNoteWriter:
    """NoteWriter backed by Groq's chat completions API. Falls back to TemplateWriter on any
    error (network, timeout, rate limit, malformed response) so note generation never breaks."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        fallback: NoteWriter | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        max_retries: int = DEFAULT_MAX_RETRIES,
        reasoning_effort: str | None = None,
    ) -> None:
        if reasoning_effort is not None and reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning_effort must be one of {REASONING_EFFORTS} or None")
        self._api_key = api_key
        self._model = model
        self._fallback = fallback or TemplateWriter()
        self._timeout = timeout
        self._max_retries = max_retries
        self._reasoning_effort = reasoning_effort

    @property
    def source_name(self) -> str:
        return f"groq:{self._model}"

    def write(self, assessment: Assessment) -> list[Claim]:
        return self.write_traced(assessment)[0]

    def write_traced(self, assessment: Assessment) -> tuple[list[Claim], str]:
        """Claims plus who actually wrote them: "groq:<model>", or "template-fallback" when Groq
        failed. build_note() stores this on the Note so a silent fallback is visible to the reader."""
        try:
            claims, _ = self.write_with_diagnostics(assessment)
            return claims, self.source_name
        except Exception:
            log.warning("Groq note generation failed, falling back to TemplateWriter", exc_info=True)
            return self._fallback.write(assessment), "template-fallback"

    def write_with_diagnostics(self, assessment: Assessment) -> tuple[list[Claim], int]:
        """Like write(), but never falls back: raises on any failure (network, bad JSON, no valid
        claims) and also reports how many model-emitted items failed Claim schema validation
        and were dropped before verification. For measuring the LLM itself, where a silent
        fallback to TemplateWriter would be counted as the LLM's own output."""
        return self._write_via_groq(assessment)

    def _write_via_groq(self, assessment: Assessment) -> tuple[list[Claim], int]:
        from groq import Groq  # imported lazily: only needed when a Groq key is configured

        client = Groq(api_key=self._api_key, timeout=self._timeout, max_retries=self._max_retries)
        extra: dict[str, Any] = {}
        if self._reasoning_effort:
            # Only sent when configured: models without reasoning support reject the parameter.
            extra["reasoning_effort"] = self._reasoning_effort
        response = client.chat.completions.create(
            model=self._model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(assessment_payload(assessment))},
            ],
            **extra,
        )
        return parse_claims(response.choices[0].message.content or "{}", "Groq")
