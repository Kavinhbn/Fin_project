from unittest.mock import MagicMock, patch

import httpx
import pytest

from api.settings import Settings
from api.writers import build_note_writer
from llm.chain import ChainNoteWriter
from llm.groq_writer import GroqNoteWriter
from llm.note import TemplateWriter, build_note
from llm.nvidia_writer import NvidiaNoteWriter
from llm.writer_common import extract_json_object, parse_claims
from tests.test_groq_writer import ASSESSMENT

GOOD = ('{"claims": [{"section": "assessment", "kind": "probability", "disease": "diabetes", "percent": 62},'
        '{"section": "next_steps", "kind": "advice", "text": "Discuss lifestyle measures."}]}')


def _http_ok(content: str) -> MagicMock:
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.raise_for_status.return_value = None
    return resp


def _http_error(status: int) -> MagicMock:
    resp = MagicMock()
    request = httpx.Request("POST", "https://x/v1/chat/completions")
    resp.raise_for_status.side_effect = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(status, request=request))
    return resp


def test_extract_json_tolerates_fences_and_preamble_but_not_garbage():
    assert extract_json_object('{"claims": []}') == {"claims": []}
    assert extract_json_object('```json\n{"claims": [1]}\n```') == {"claims": [1]}
    assert extract_json_object('Here is the JSON: {"claims": [2]} Hope that helps.') == {"claims": [2]}
    for bad in ("not json at all", "[1, 2]", ""):
        with pytest.raises((ValueError, TypeError)):
            extract_json_object(bad)


def test_parse_claims_counts_schema_invalid_items():
    claims, malformed = parse_claims(GOOD[:-2] + ', {"kind": "nonsense"}]}', "X")
    assert len(claims) == 2 and malformed == 1


def test_nvidia_writer_builds_an_openai_compatible_request():
    with patch("httpx.post", return_value=_http_ok(GOOD)) as post:
        writer = NvidiaNoteWriter(api_key="nv-key", model="m", base_url="https://host/v1/")
        claims, malformed = writer.write_with_diagnostics(ASSESSMENT)
    assert len(claims) == 2 and malformed == 0
    args, kwargs = post.call_args
    assert args[0] == "https://host/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer nv-key"
    assert kwargs["json"]["model"] == "m" and kwargs["json"]["response_format"] == {"type": "json_object"}
    assert kwargs["timeout"] == 60.0
    # The prompt carries percentages and feature names, never the raw patient inputs.
    user_msg = kwargs["json"]["messages"][1]["content"]
    assert "probability_percent" in user_msg and '"age"' not in user_msg and '"bmi"' not in user_msg


def test_nvidia_json_mode_can_be_disabled():
    with patch("httpx.post", return_value=_http_ok(GOOD)) as post:
        NvidiaNoteWriter(api_key="k", json_mode=False).write(ASSESSMENT)
    assert "response_format" not in post.call_args.kwargs["json"]


def test_nvidia_failures_fall_back_to_template_and_are_labelled():
    for failing in (_http_error(401), _http_error(429)):
        with patch("httpx.post", return_value=failing):
            note = build_note(ASSESSMENT, NvidiaNoteWriter(api_key="k"))
        assert note.writer == "template-fallback" and note.verifier.checked > 0
    with patch("httpx.post", side_effect=httpx.ConnectTimeout("slow")):
        assert NvidiaNoteWriter(api_key="k").write(ASSESSMENT) == TemplateWriter().write(ASSESSMENT)


def test_nvidia_note_records_its_source_and_is_still_verified():
    bad = GOOD.replace('"percent": 62', '"percent": 99')
    with patch("httpx.post", return_value=_http_ok(bad)):
        note = build_note(ASSESSMENT, NvidiaNoteWriter(api_key="k", model="nemo"))
    assert note.writer == "nvidia:nemo"
    assert len(note.verifier.flagged) == 1  # wrong percent dropped, exactly as for Groq


def test_chain_uses_next_provider_when_first_fails():
    fake_groq = MagicMock()
    fake_groq.chat.completions.create.side_effect = RuntimeError("429")
    groq_writer = GroqNoteWriter(api_key="g", model="gm")
    nv = NvidiaNoteWriter(api_key="n", model="nm")
    with patch("groq.Groq", return_value=fake_groq), patch("httpx.post", return_value=_http_ok(GOOD)):
        note = build_note(ASSESSMENT, ChainNoteWriter([groq_writer, nv]))
    assert note.writer == "nvidia:nm"


def test_chain_prefers_first_and_ends_in_template_when_all_fail():
    fake_groq = MagicMock()
    fake_groq.chat.completions.create.return_value = MagicMock(choices=[MagicMock(message=MagicMock(content=GOOD))])
    with patch("groq.Groq", return_value=fake_groq), patch("httpx.post") as post:
        note = build_note(ASSESSMENT, ChainNoteWriter([GroqNoteWriter(api_key="g", model="gm"),
                                                       NvidiaNoteWriter(api_key="n")]))
    assert note.writer == "groq:gm" and not post.called
    with patch("groq.Groq", side_effect=RuntimeError("down")), patch("httpx.post", return_value=_http_error(500)):
        note = build_note(ASSESSMENT, ChainNoteWriter([GroqNoteWriter(api_key="g"), NvidiaNoteWriter(api_key="n")]))
    assert note.writer == "template-fallback"
    with pytest.raises(ValueError):
        ChainNoteWriter([])


def _cfg(**kw) -> Settings:
    return Settings(**kw)


def test_provider_selection_matrix():
    assert build_note_writer(_cfg()) is None
    assert isinstance(build_note_writer(_cfg(groq_api_key="g")), GroqNoteWriter)
    assert isinstance(build_note_writer(_cfg(nvidia_api_key="n")), NvidiaNoteWriter)
    both = {"groq_api_key": "g", "nvidia_api_key": "n"}
    assert isinstance(build_note_writer(_cfg(**both)), GroqNoteWriter)  # auto: groq wins
    assert isinstance(build_note_writer(_cfg(llm_provider="nvidia", **both)), NvidiaNoteWriter)
    assert isinstance(build_note_writer(_cfg(llm_provider="chain", **both)), ChainNoteWriter)


def test_named_provider_without_its_key_is_a_loud_error_not_a_silent_downgrade():
    for provider, keys in (("groq", {"nvidia_api_key": "n"}), ("nvidia", {"groq_api_key": "g"}),
                           ("chain", {"groq_api_key": "g"})):
        with pytest.raises(ValueError):
            build_note_writer(_cfg(llm_provider=provider, **keys))


def test_settings_read_provider_variables(monkeypatch):
    for name in ("LLM_PROVIDER", "NVIDIA_API_KEY", "NVIDIA_MODEL", "NVIDIA_JSON_MODE", "NVIDIA_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)
    cfg = Settings.from_env()
    assert (cfg.llm_provider, cfg.nvidia_model, cfg.nvidia_json_mode, cfg.nvidia_timeout_s) == (
        "auto", "nvidia/nemotron-3-ultra-550b-a55b", True, 60.0)
    monkeypatch.setenv("LLM_PROVIDER", "Chain")
    monkeypatch.setenv("NVIDIA_JSON_MODE", "0")
    cfg = Settings.from_env()
    assert cfg.llm_provider == "chain" and cfg.nvidia_json_mode is False
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    with pytest.raises(ValueError):
        Settings.from_env()


def test_nvidia_thinking_switch_is_sent_only_when_set():
    from llm.nvidia_writer import parse_thinking

    assert (parse_thinking(""), parse_thinking("0"), parse_thinking("Off"), parse_thinking("1")) == (None, False, False, True)
    with patch("httpx.post", return_value=_http_ok(GOOD)) as post:
        NvidiaNoteWriter(api_key="k").write(ASSESSMENT)
        assert "chat_template_kwargs" not in post.call_args.kwargs["json"]
        NvidiaNoteWriter(api_key="k", enable_thinking=False).write(ASSESSMENT)
        assert post.call_args.kwargs["json"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_advice_sentences_always_end_with_punctuation_when_rendered():
    from llm.note import Claim, render

    assert render(Claim(section="next_steps", kind="advice", text="Discuss diet and exercise")) == "Discuss diet and exercise."
    assert render(Claim(section="next_steps", kind="advice", text="Recheck blood pressure.")) == "Recheck blood pressure."
    assert render(Claim(section="next_steps", kind="advice", text="  ")) == ""
