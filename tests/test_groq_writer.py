from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

from common.schemas import (
    Assessment,
    CvdPathways,
    DiseaseExplanation,
    DiseaseRisk,
    Driver,
    PatientInput,
)
from llm.groq_writer import GroqNoteWriter
from llm.note import TemplateWriter, verify

ASSESSMENT = Assessment(
    id="A-1", version=1, created_at=datetime.now(timezone.utc), created_by="dev@example.org",
    mode="strict",
    input=PatientInput(age=58, sex="male", bmi=31),
    risks={
        "diabetes": DiseaseRisk(probability=0.62, level="high"),
        "hypertension": DiseaseRisk(probability=0.3, level="moderate"),
        "cvd": DiseaseRisk(probability=0.4, level="moderate"),
    },
    explanation={
        "diabetes": DiseaseExplanation(positive=[Driver(feature="BMI", value="31", contribution=0.1)], negative=[]),
        "hypertension": DiseaseExplanation(positive=[], negative=[]),
        "cvd": DiseaseExplanation(positive=[], negative=[]),
    },
    cvd_pathways=CvdPathways(direct=0.5, via_diabetes=0.3, via_hypertension=0.2),
    model_version="test", disclaimer="x",
)


def _groq_response(content: str) -> MagicMock:
    message = MagicMock(content=content)
    choice = MagicMock(message=message)
    return MagicMock(choices=[choice])


def test_well_formed_groq_response_parses_into_claims():
    payload = (
        '{"claims": ['
        '{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62},'
        '{"section": "catalysts", "kind": "driver", "disease": "diabetes", "feature": "BMI", "direction": "raises"},'
        '{"section": "next_steps", "kind": "advice", "text": "Discuss lifestyle measures."}'
        ']}'
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response(payload)
    with patch("groq.Groq", return_value=fake_client):
        writer = GroqNoteWriter(api_key="test-key")
        claims = writer.write(ASSESSMENT)
    assert len(claims) == 3
    kept, result = verify(claims, ASSESSMENT)
    assert result.flagged == []
    assert len(kept) == 3


def test_malformed_response_falls_back_to_template_writer():
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response("not json at all")
    with patch("groq.Groq", return_value=fake_client):
        writer = GroqNoteWriter(api_key="test-key")
        claims = writer.write(ASSESSMENT)
    assert claims == TemplateWriter().write(ASSESSMENT)


def test_network_error_falls_back_to_template_writer():
    with patch("groq.Groq", side_effect=RuntimeError("connection refused")):
        writer = GroqNoteWriter(api_key="test-key")
        claims = writer.write(ASSESSMENT)
    assert claims == TemplateWriter().write(ASSESSMENT)


def test_empty_claims_list_falls_back_to_template_writer():
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response('{"claims": []}')
    with patch("groq.Groq", return_value=fake_client):
        writer = GroqNoteWriter(api_key="test-key")
        claims = writer.write(ASSESSMENT)
    assert claims == TemplateWriter().write(ASSESSMENT)


def test_write_with_diagnostics_never_falls_back_and_raises_on_network_error():
    import pytest

    with patch("groq.Groq", side_effect=RuntimeError("connection refused")):
        writer = GroqNoteWriter(api_key="test-key")
        with pytest.raises(RuntimeError):
            writer.write_with_diagnostics(ASSESSMENT)


def test_write_with_diagnostics_raises_when_no_valid_claims():
    import pytest

    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response('{"claims": [{"kind": "nonsense"}]}')
    with patch("groq.Groq", return_value=fake_client):
        writer = GroqNoteWriter(api_key="test-key")
        with pytest.raises(ValueError):
            writer.write_with_diagnostics(ASSESSMENT)


def test_write_with_diagnostics_counts_schema_invalid_claims():
    payload = (
        '{"claims": ['
        '{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62},'
        '{"section": "not-a-section", "kind": "probability"}'
        ']}'
    )
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response(payload)
    with patch("groq.Groq", return_value=fake_client):
        claims, malformed = GroqNoteWriter(api_key="test-key").write_with_diagnostics(ASSESSMENT)
    assert len(claims) == 1 and malformed == 1


def test_client_is_built_with_bounded_timeout_and_no_retries_by_default():
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response(
        '{"claims": [{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62}]}'
    )
    with patch("groq.Groq", return_value=fake_client) as groq_cls:
        GroqNoteWriter(api_key="test-key").write(ASSESSMENT)
    kwargs = groq_cls.call_args.kwargs
    assert kwargs["timeout"] == 45.0  # measured p95 was 30.6s; the old 10s default fell back on 68% of calls
    assert kwargs["max_retries"] == 0  # each SDK retry would re-wait a full timeout


def test_reasoning_effort_is_only_sent_when_configured():
    fake_client = MagicMock()
    fake_client.chat.completions.create.return_value = _groq_response(
        '{"claims": [{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62}]}'
    )
    with patch("groq.Groq", return_value=fake_client):
        GroqNoteWriter(api_key="test-key").write(ASSESSMENT)
        assert "reasoning_effort" not in fake_client.chat.completions.create.call_args.kwargs
        GroqNoteWriter(api_key="test-key", reasoning_effort="low").write(ASSESSMENT)
        assert fake_client.chat.completions.create.call_args.kwargs["reasoning_effort"] == "low"


def test_invalid_reasoning_effort_is_rejected():
    import pytest

    with pytest.raises(ValueError):
        GroqNoteWriter(api_key="test-key", reasoning_effort="extreme")


def test_settings_groq_defaults_and_env_overrides(monkeypatch):
    import pytest

    from api.settings import Settings

    for name in ("GROQ_TIMEOUT_S", "GROQ_MAX_RETRIES", "GROQ_REASONING_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    cfg = Settings.from_env()
    assert (cfg.groq_timeout_s, cfg.groq_max_retries, cfg.groq_reasoning_effort) == (45.0, 0, "")

    monkeypatch.setenv("GROQ_TIMEOUT_S", "60")
    monkeypatch.setenv("GROQ_MAX_RETRIES", "1")
    monkeypatch.setenv("GROQ_REASONING_EFFORT", "Low")
    cfg = Settings.from_env()
    assert (cfg.groq_timeout_s, cfg.groq_max_retries, cfg.groq_reasoning_effort) == (60.0, 1, "low")

    monkeypatch.setenv("GROQ_REASONING_EFFORT", "extreme")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_note_records_who_wrote_it_including_silent_fallback():
    from llm.note import build_note

    good = '{"claims": [{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62}]}'
    fake_ok = MagicMock()
    fake_ok.chat.completions.create.return_value = _groq_response(good)
    with patch("groq.Groq", return_value=fake_ok):
        assert build_note(ASSESSMENT, GroqNoteWriter(api_key="k", model="m1")).writer == "groq:m1"
    with patch("groq.Groq", side_effect=RuntimeError("timeout")):
        note = build_note(ASSESSMENT, GroqNoteWriter(api_key="k"))
    assert note.writer == "template-fallback"
    assert note.verifier.checked > 0  # the fallback note is still fully verified
    assert build_note(ASSESSMENT).writer == "template"


def test_groq_note_with_a_treatment_order_is_stripped_before_rendering():
    from llm.note import build_note

    payload = ('{"claims": [{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62},'
               '{"section": "next_steps", "kind": "advice", "text": "Begin metformin therapy now."},'
               '{"section": "next_steps", "kind": "advice", "text": "Discuss a daily dose of brisk walking."}]}')
    fake = MagicMock()
    fake.chat.completions.create.return_value = _groq_response(payload)
    with patch("groq.Groq", return_value=fake):
        note = build_note(ASSESSMENT, GroqNoteWriter(api_key="k"))
    text = " ".join(s.body for s in note.sections)
    assert "metformin" not in text and "brisk walking" in text
    assert len(note.verifier.flagged) == 1
