"""Try several LLM writers in order, then the deterministic template.

Each provider is optional and independently rate limited, so a 429 or outage on the first should
not drop the note straight to the template if a second provider is configured. The Note records
which one actually wrote it (`Note.writer`)."""
from __future__ import annotations

import logging
from typing import Protocol

from common.schemas import Assessment
from llm.note import Claim, NoteWriter, TemplateWriter

log = logging.getLogger("llm.chain")


class DiagnosticWriter(Protocol):
    @property
    def source_name(self) -> str: ...

    def write_with_diagnostics(self, assessment: Assessment) -> tuple[list[Claim], int]: ...


class ChainNoteWriter:
    def __init__(self, writers: list[DiagnosticWriter], fallback: NoteWriter | None = None) -> None:
        if not writers:
            raise ValueError("ChainNoteWriter needs at least one writer")
        self._writers = writers
        self._fallback = fallback or TemplateWriter()

    @property
    def source_name(self) -> str:
        return "chain:" + ">".join(w.source_name for w in self._writers)

    def write(self, assessment: Assessment) -> list[Claim]:
        return self.write_traced(assessment)[0]

    def write_traced(self, assessment: Assessment) -> tuple[list[Claim], str]:
        for writer in self._writers:
            try:
                claims, _ = writer.write_with_diagnostics(assessment)
                return claims, writer.source_name
            except Exception:
                log.warning("%s failed, trying the next writer", writer.source_name, exc_info=True)
        return self._fallback.write(assessment), "template-fallback"
