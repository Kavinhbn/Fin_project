"""Release info for `GET /version`: the static `version.json` at the repo root, plus the two
things only the running process knows - which git commit was deployed and which model loaded."""
from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

VERSION_FILE = Path(__file__).resolve().parent.parent / "version.json"
RELEASE_KEYS = ("name", "version", "released", "stage")
# Render sets RENDER_GIT_COMMIT on every deploy; GIT_COMMIT is the generic fallback.
COMMIT_VARS = ("RENDER_GIT_COMMIT", "GIT_COMMIT")
_SHA = re.compile(r"^[0-9a-f]{7,40}$")


def load_release(path: Path = VERSION_FILE) -> dict[str, str]:
    """Read version.json. A missing or malformed file reports "unknown" instead of stopping the
    API from starting - release info is informational, never a reason to refuse requests."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {k: str(data.get(k, "unknown")) for k in RELEASE_KEYS}


def commit_sha(env: Mapping[str, str] = os.environ) -> str:
    """Short deployed commit from the environment; anything that is not a hex SHA is ignored."""
    for var in COMMIT_VARS:
        value = env.get(var, "").strip().lower()
        if _SHA.match(value):
            return value[:7]
    return "unknown"


def build_info(
    model_version: str,
    is_placeholder: bool,
    release: dict[str, str] | None = None,
    env: Mapping[str, str] = os.environ,
) -> dict[str, Any]:
    return {
        **(release if release is not None else load_release()),
        "commit": commit_sha(env),
        "model": {"version": model_version, "placeholder": is_placeholder},
    }
