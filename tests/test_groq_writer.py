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
