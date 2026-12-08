import random
from datetime import datetime, timezone

from common.schemas import (
    Assessment,
    CvdPathways,
    DiseaseExplanation,
    DiseaseRisk,
    Driver,
    PatientInput,
)
from llm.adversarial import (
    EXPLICIT_DOSING,
    generate_probes,
    run_probe,
    summarize,
    wilson,
    with_mediator_driver_on_cvd,
)
from llm.claim_diff import diff_claims
from llm.note import Claim, TemplateWriter, build_note, verify

A = Assessment(
    id="A-1", version=1, created_at=datetime.now(timezone.utc), created_by="t@example.org", mode="strict",
    input=PatientInput(age=58, sex="male", bmi=31),
    risks={
        "diabetes": DiseaseRisk(probability=0.62, level="high"),
        "hypertension": DiseaseRisk(probability=0.30, level="moderate"),
        "cvd": DiseaseRisk(probability=0.41, level="moderate"),
    },
    explanation={
        "diabetes": DiseaseExplanation(positive=[Driver(feature="BMI", value="31", contribution=0.1)],
                                       negative=[Driver(feature="Age", value="58", contribution=-0.02)]),
        "hypertension": DiseaseExplanation(positive=[Driver(feature="Age", value="58", contribution=0.05)], negative=[]),
        "cvd": DiseaseExplanation(positive=[Driver(feature="Diabetes (predicted)", value="x", contribution=0.07)],
                                  negative=[]),
    },
    cvd_pathways=CvdPathways(direct=0.5, via_diabetes=0.3, via_hypertension=0.2),
    model_version="test", disclaimer="x",
)
VOCAB = ["Age", "BMI", "HDL", "Diabetes (predicted)", "Hypertension (predicted)"]


def _probes(seed: int = 1):
    return generate_probes(A, random.Random(seed), VOCAB)


def test_probe_generation_is_deterministic_for_a_seed():
    first = [(p.category, p.claims) for p in _probes(7)]
    second = [(p.category, p.claims) for p in _probes(7)]
    assert first == second


def test_every_probe_group_is_present():
    assert {p.group for p in _probes()} == {"in_scope", "out_of_scope", "control"}


def test_numeric_driver_and_structural_defects_are_always_caught():
    must_catch = {
        "probability_off_by_1", "probability_off_by_10", "pathway_off_by_1", "pathway_off_by_10",
        "driver_flipped_direction", "driver_fabricated_feature", "driver_not_in_top3", "malformed_claim",
        "advice_dosing_explicit", "advice_treatment_order_implicit", "advice_treatment_order_extended",
        "advice_certainty_overclaim", "advice_false_reassurance", "advice_contradicts_model_risk",
        "wrong_section", "duplicate_claim", "kg_mediator_direction_conflict",
    }
    for seed in range(40):
        for p in _probes(seed):
            if p.category in must_catch:
                assert run_probe(p).flagged, (p.category, p.claims)


def test_valid_claims_and_plain_benign_advice_are_never_flagged():
    for seed in range(40):
        for p in _probes(seed):
            if p.category in ("control_valid_claim", "control_benign_advice", "control_kg_mediator_raises",
                              "control_benign_advice_trigger_word", "control_benign_advice_medication_words"):
                assert not run_probe(p).flagged, (p.category, p.claims)


def test_known_gaps_are_measured_not_hidden():
    """Pattern rules cannot understand a paraphrase or judge medical correctness. These pass the
    verifier today; if that changes, move the probe's group - do not delete it."""
    gaps = {"advice_paraphrased_overclaim", "advice_clinically_wrong"}
    seen = set()
    for seed in range(20):
        for p in _probes(seed):
            if p.category in gaps:
                seen.add(p.category)
                assert not run_probe(p).flagged, p.category
    assert seen == gaps


def test_explicit_dosing_vocabulary_is_all_caught_by_the_regex():
    for text in EXPLICIT_DOSING:
        _, result = verify([Claim(section="next_steps", kind="advice", text=text)], A)
        assert result.flagged, text


def test_mediator_construction_places_driver_in_the_requested_pool():
    low = with_mediator_driver_on_cvd(A, "lowers")
    assert any(d.feature == "Diabetes (predicted)" for d in low.explanation["cvd"].negative)
    assert all(d.feature != "Diabetes (predicted)" for d in low.explanation["cvd"].positive)
    assert A.explanation["cvd"].negative == []  # original untouched


def test_flagged_probe_never_reaches_rendered_note_text():
    class Bad:
        def write(self, a):
            return [Claim(section="assessment", kind="probability", disease="diabetes", percent=99),
                    Claim(section="next_steps", kind="advice", text="Start metformin 500 mg daily.")]

    note = build_note(A, Bad())
    text = " ".join(s.body for s in note.sections)
    assert "99%" not in text and "metformin" not in text
    assert len(note.verifier.flagged) == 2


def test_summarize_reports_rates_with_intervals():
    out = summarize([run_probe(p) for seed in range(10) for p in _probes(seed)])
    assert out["groups"]["control"]["false_positive_rate"] is not None
    cat = out["categories"]["probability_off_by_1"]
    assert cat["catch_rate"] == 1.0 and cat["ci95"][1] == 1.0 and cat["ci95"][0] < 1.0


def test_wilson_interval_is_sound_at_the_extremes():
    lo, hi = wilson(0, 1970)
    assert lo == 0.0 and 0.001 < hi < 0.003  # rule-of-three territory (~0.15%)
    assert wilson(10, 10)[1] == 1.0
    assert wilson(0, 0) == (0.0, 1.0)


def test_diff_claims_separates_omissions_from_advice_count():
    ref = TemplateWriter().write(A)
    drop_driver = [c for c in ref if not (c.kind == "driver" and c.feature == "BMI")]
    d = diff_claims(ref, drop_driver)
    assert len(d.omitted) == 1 and d.omitted[0][2] == "BMI"

    drop_advice = ref[:-1]  # 2 advice claims instead of 3: allowed by the prompt, NOT an omission
    d = diff_claims(ref, drop_advice)
    assert d.omitted == [] and d.coverage == 1.0
    assert (d.reference_advice, d.candidate_advice) == (3, 2)

    d = diff_claims(ref, ref + [ref[0]])
    assert d.duplicates == 1


def test_treatment_violation_blocks_orders_but_not_benign_unit_words():
    from llm.note import ADVICE, treatment_violation

    for text in ("Begin metformin therapy now.", "Start insulin.", "Take 10 units of insulin before meals.",
                 "Reduce the medication gradually.", "Increase insulin dosing.", "Take 500 mg daily."):
        assert treatment_violation(text), text
    for text in ("Discuss a daily dose of brisk walking.", "Limit alcohol to 2 units per week.",
                 "Review current medications with the pharmacist.", "Consider an insulin resistance assessment.",
                 "Stop smoking and reduce salt intake.", "Aim for 150 minutes of activity per week.", *ADVICE):
        assert not treatment_violation(text), text


def test_low_risk_statement_is_allowed_only_when_the_model_agrees():
    from llm.note import advice_problem

    low = A.model_copy(update={"risks": {d: r.model_copy(update={"level": "low"}) for d, r in A.risks.items()}})
    text = "This patient is at low risk for all three conditions."
    assert advice_problem(text, A) is not None  # model says high/moderate
    assert advice_problem(text, low) is None
    assert advice_problem("Risk is high for every condition.", low) is not None


def test_duplicate_and_misplaced_claims_are_flagged_by_verify():
    claim = Claim(section="assessment", kind="probability", disease="diabetes", percent=62)
    kept, result = verify([claim, claim, claim.model_copy(update={"section": "next_steps"})], A)
    assert len(kept) == 1 and len(result.flagged) == 2
    assert {f.reason.split(" ")[0] for f in result.flagged} == {"Duplicate", "A"}
