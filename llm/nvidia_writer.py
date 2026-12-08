"""LLM note-writer backed by NVIDIA's hosted API catalog (build.nvidia.com), which speaks the
OpenAI chat-completions protocol. Implemented with plain httpx so no extra SDK is needed.

Developer/evaluation use: NVIDIA's free hosted access is a trial (testing and evaluation, rate
limited, terms may allow NVIDIA to use prompts and outputs). The prompt carries only risk
percentages and feature names, never raw patient inputs. Like every writer, this one does not
self-verify: build_note() runs verify() on whatever it returns.
"""
from __future__ import annotations

import json
import logging

import httpx

from common.schemas import Assessment
from llm.note import Claim, NoteWriter, TemplateWriter
from llm.writer_common import SYSTEM_PROMPT, assessment_payload, parse_claims

log = logging.getLogger("llm.nvidia_writer")

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
# A 550B-parameter model with no latency measurement yet: generous until scripts/evaluate_note_writer.py
# --provider nvidia says otherwise.
DEFAULT_TIMEOUT_S = 60.0


def parse_thinking(value: str) -> bool | None:
    """NVIDIA_ENABLE_THINKING: blank = leave the provider default; 0/false/no/off = disable."""
    v = value.strip().lower()
    if not v:
        return None
    return v not in ("0", "false", "no", "off")


class NvidiaNoteWriter:
    """NoteWriter for NVIDIA-hosted models. Falls back to TemplateWriter on any error."""

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        fallback: NoteWriter | None = None,
        timeout: float = DEFAULT_TIMEOUT_S,
        json_mode: bool = True,
        enable_thinking: bool | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._fallback = fallback or TemplateWriter()
        self._timeout = timeout
        # Some hosted models reject response_format; NVIDIA_JSON_MODE=0 turns it off and the
        # tolerant parser in writer_common still extracts the object from a plain reply.
        self._json_mode = json_mode
        # Nemotron 3 is a reasoning model; the note task (restate given numbers as claims) needs no
        # chain of thought, and thinking is what makes a 550B model slow. None = provider default.
        self._enable_thinking = enable_thinking

    @property
    def source_name(self) -> str:
        return f"nvidia:{self._model}"

    def write(self, assessment: Assessment) -> list[Claim]:
        return self.write_traced(assessment)[0]

    def write_traced(self, assessment: Assessment) -> tuple[list[Claim], str]:
        try:
            claims, _ = self.write_with_diagnostics(assessment)
            return claims, self.source_name
        except Exception:
            log.warning("NVIDIA note generation failed, falling back to TemplateWriter", exc_info=True)
            return self._fallback.write(assessment), "template-fallback"

    def write_with_diagnostics(self, assessment: Assessment) -> tuple[list[Claim], int]:
        """Never falls back: raises on any failure. See GroqNoteWriter.write_with_diagnostics."""
        body: dict[str, object] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(assessment_payload(assessment))},
            ],
            "temperature": 0,
        }
        if self._json_mode:
            body["response_format"] = {"type": "json_object"}
        if self._enable_thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self._enable_thinking}
        response = httpx.post(
            f"{self._base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self._api_key}", "Accept": "application/json"},
            json=body,
            timeout=self._timeout,
        )
        response.raise_for_status()
        message = response.json()["choices"][0]["message"]
        return parse_claims(message.get("content") or "{}", "NVIDIA")
