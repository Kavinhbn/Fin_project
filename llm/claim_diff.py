"""Compare two claim lists for completeness (what a writer left out), separate from the
verifier, which only checks that stated claims are true.

Structured claims (probability / driver / pathway) are the verifiable core of a note: each one
has a canonical identity, so omissions can be counted exactly. Advice claims carry free text and
are legitimately variable in number (the Groq prompt allows 2-3), so they are compared by count
and kept out of the omission rate - otherwise a prompt-permitted 2-vs-3 advice difference would
be misreported as a dropped finding.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from llm.note import Claim

StructuredKey = tuple[str, str | None, str | None, str | None, str | None]


def structured_key(c: Claim) -> StructuredKey:
    """Identity of a verifiable claim, ignoring the stated number (a wrong number is the
    verifier's job to flag, not an omission)."""
    return (c.kind, c.disease, c.feature, c.direction, c.pathway)


@dataclass
class ClaimDiff:
    reference_structured: int
    covered: int
    omitted: list[StructuredKey] = field(default_factory=list)
    extra: list[StructuredKey] = field(default_factory=list)  # structured claims the reference lacks
    duplicates: int = 0
    reference_advice: int = 0
    candidate_advice: int = 0

    @property
    def coverage(self) -> float:
        return self.covered / self.reference_structured if self.reference_structured else 1.0


def diff_claims(reference: list[Claim], candidate: list[Claim]) -> ClaimDiff:
    ref = Counter(structured_key(c) for c in reference if c.kind != "advice")
    cand = Counter(structured_key(c) for c in candidate if c.kind != "advice")
    covered_keys = set(ref) & set(cand)
    return ClaimDiff(
        reference_structured=sum(ref.values()),
        covered=sum(ref[k] for k in covered_keys),
        omitted=sorted((k for k in ref if k not in cand), key=str),
        extra=sorted((k for k in cand if k not in ref), key=str),
        duplicates=sum(n - 1 for n in cand.values() if n > 1),
        reference_advice=sum(1 for c in reference if c.kind == "advice"),
        candidate_advice=sum(1 for c in candidate if c.kind == "advice"),
    )
