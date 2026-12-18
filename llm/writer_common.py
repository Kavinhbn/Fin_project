"""Pieces every LLM note-writer shares: the prompt, the model-output payload and tolerant
parsing of the reply into schema-valid Claims. Nothing here touches the network."""
from __future__ import annotations

import json
import logging
import re

from common.config import percent
from common.schemas import Assessment
from llm.note import Claim

log = logging.getLogger("llm.writer_common")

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


def assessment_payload(a: Assessment) -> dict:
    return {
        "risks": {d: {"probability_percent": percent(a.risks[d].probability)} for d in a.risks},
        "drivers": {
            d: {
                "positive": [x.feature for x in a.explanation[d].positive],
                "negative": [x.feature for x in a.explanation[d].negative],
            }
            for d in a.explanation
        },
        "cvd_pathway_percent": {
            "via_diabetes": percent(a.cvd_pathways.via_diabetes),
            "via_hypertension": percent(a.cvd_pathways.via_hypertension),
            "direct": percent(a.cvd_pathways.direct),
        },
    }


def extract_json_object(content: str) -> dict:
    """Parse a model reply that should be a JSON object. Tolerates a ```json fence or a short
    preamble/epilogue (some providers and reasoning models add them even in JSON mode) but never
    invents content: if no object can be parsed this raises."""
    text = content.strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
        candidate = fenced.group(1) if fenced else text[text.find("{"): text.rfind("}") + 1]
        value = json.loads(candidate)  # raises JSONDecodeError if there is no object
    if not isinstance(value, dict):
        raise TypeError("model reply is not a JSON object")
    return value


def parse_claims(content: str, provider: str) -> tuple[list[Claim], int]:
    """Reply text -> (schema-valid claims, number of items dropped for failing the schema)."""
    payload = extract_json_object(content or "{}")
    claims: list[Claim] = []
    malformed = 0
    for item in payload.get("claims", []):
        try:
            claims.append(Claim.model_validate(item))
        except Exception:  # skip one malformed claim, don't drop the whole note
            malformed += 1
            log.debug("Skipping malformed claim from %s: %r", provider, item, exc_info=True)
    if not claims:
        raise ValueError(f"{provider} returned no schema-valid claims")
    return claims, malformed
