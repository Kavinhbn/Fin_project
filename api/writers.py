"""Choose the note writer from settings. Separate from main.py so the selection logic is unit
testable without importing the app (which builds the default app at import time)."""
from __future__ import annotations

from api.settings import Settings
from llm.chain import ChainNoteWriter
from llm.groq_writer import GroqNoteWriter
from llm.note import NoteWriter
from llm.nvidia_writer import NvidiaNoteWriter


def _groq(cfg: Settings) -> GroqNoteWriter:
    return GroqNoteWriter(
        api_key=cfg.groq_api_key, model=cfg.groq_model, timeout=cfg.groq_timeout_s,
        max_retries=cfg.groq_max_retries, reasoning_effort=cfg.groq_reasoning_effort or None,
    )


def _nvidia(cfg: Settings) -> NvidiaNoteWriter:
    return NvidiaNoteWriter(
        api_key=cfg.nvidia_api_key, model=cfg.nvidia_model, base_url=cfg.nvidia_base_url,
        timeout=cfg.nvidia_timeout_s, json_mode=cfg.nvidia_json_mode,
        enable_thinking=cfg.nvidia_enable_thinking,
    )


def build_note_writer(cfg: Settings) -> NoteWriter | None:
    """None means "use the template" (build_note's default). A named provider whose key is
    missing is a configuration error, not a silent downgrade."""
    provider = cfg.llm_provider
    if provider == "auto":
        provider = "groq" if cfg.groq_api_key else "nvidia" if cfg.nvidia_api_key else ""
        if not provider:
            return None
    if provider == "groq":
        if not cfg.groq_api_key:
            raise ValueError("LLM_PROVIDER=groq needs GROQ_API_KEY")
        return _groq(cfg)
    if provider == "nvidia":
        if not cfg.nvidia_api_key:
            raise ValueError("LLM_PROVIDER=nvidia needs NVIDIA_API_KEY")
        return _nvidia(cfg)
    if not (cfg.groq_api_key and cfg.nvidia_api_key):
        raise ValueError("LLM_PROVIDER=chain needs both GROQ_API_KEY and NVIDIA_API_KEY")
    return ChainNoteWriter([_groq(cfg), _nvidia(cfg)])
