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

from common.schemas import Assessment
from llm.note import Claim, NoteWriter, TemplateWriter

log = logging.getLogger("llm.groq_writer")

SYSTEM_PROMPT = """You are a clinical documentation assistant. You will be given a patient's \
modelled disease-risk data as JSON. Produce a JSON object {"claims": [...]} where each item \
is one claim about that data, using ONLY these fields and ONLY these closed vocabularies - any \
value outside them will be discarded:

- section: one of "assessment", "catalysts", "cross_disease", "next_steps"
- kind: one of "probability", "driver", "pathway", "advice"
- disease: one of "diabetes", "hypertension", "cvd" (omit for advice claims)
- feature: the exact feature name as given in the input data (driver claims only)
- direction: "raises" or "lowers" (driver claims only)
- pathway: one of "via_diabetes", "via_hypertension", "direct" (pathway claims only)
- percent: the exact integer percent as given in the input data (probability/pathway claims only)
- text: short clinical advice text, no dosing/prescribing language (advice claims only)

Rules:
- Restate the given risks, drivers and pathway shares exactly - do not invent numbers, features \
or diseases not present in the input.
- One probability claim per disease (kind="probability", section="assessment").
- One driver claim per listed positive/negative driver (kind="driver", section="catalysts").
- One pathway claim per listed pathway share (kind="pathway", section="cross_disease", disease="cvd").
- 2-3 advice claims (kind="advice", section="next_steps") suggesting confirmatory tests or \
lifestyle discussion - never a specific drug, dose, or treatment order.
- Output strictly the JSON object, no prose."""


def _assessment_payload(a: Assessment) -> dict:
    return {
        "risks": {d: {"probability_percent": round(a.risks[d].probability * 100)} for d in a.risks},
        "drivers": {
            d: {
                "positive": [x.feature for x in a.explanation[d].positive],
                "negative": [x.feature for x in a.explanation[d].negative],
            }
            for d in a.explanation
        },
        "cvd_pathway_percent": {
            "via_diabetes": round(a.cvd_pathways.via_diabetes * 100),
            "via_hypertension": round(a.cvd_pathways.via_hypertension * 100),
            "direct": round(a.cvd_pathways.direct * 100),
        },
    }


class GroqNoteWriter:
    """NoteWriter backed by Groq's chat completions API. Falls back to TemplateWriter on any
    error (network, timeout, rate limit, malformed response) so note generation never breaks."""

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        fallback: NoteWriter | None = None,
        timeout: float = 10.0,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._fallback = fallback or TemplateWriter()
        self._timeout = timeout

    def write(self, assessment: Assessment) -> list[Claim]:
        try:
            return self._write_via_groq(assessment)
        except Exception:
            log.warning("Groq note generation failed, falling back to TemplateWriter", exc_info=True)
            return self._fallback.write(assessment)

    def _write_via_groq(self, assessment: Assessment) -> list[Claim]:
        from groq import Groq  # imported lazily: only needed when a Groq key is configured

        client = Groq(api_key=self._api_key, timeout=self._timeout)
        response = client.chat.completions.create(
            model=self._model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(_assessment_payload(assessment))},
            ],
        )
        content = response.choices[0].message.content or "{}"
        payload = json.loads(content)
        claims: list[Claim] = []
        for item in payload.get("claims", []):
            try:
                claims.append(Claim.model_validate(item))
            except Exception:  # skip one malformed claim, don't drop the whole note
                log.debug("Skipping malformed claim from Groq: %r", item, exc_info=True)
        return claims or self._fallback.write(assessment)
