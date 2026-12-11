import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.settings import Settings
from api.store import InMemoryRepository
from api.version import RELEASE_KEYS, VERSION_FILE, build_info, commit_sha, load_release
from models.placeholder import PlaceholderModel

ROOT = Path(__file__).resolve().parent.parent
FULL_SHA = "573732dbd52463389d3680a3b26e2b6b8bb1fa36"


@pytest.fixture(autouse=True)
def no_commit_env(monkeypatch):
    monkeypatch.delenv("RENDER_GIT_COMMIT", raising=False)
    monkeypatch.delenv("GIT_COMMIT", raising=False)


def make(**over) -> TestClient:
    return TestClient(create_app(settings=Settings(**over), repo=InMemoryRepository(), model=PlaceholderModel()),
                      base_url="https://testserver")


def test_version_file_is_well_formed():
    data = json.loads(VERSION_FILE.read_text(encoding="utf-8"))
    assert set(data) == set(RELEASE_KEYS)
    assert re.fullmatch(r"\d+\.\d+\.\d+", data["version"])
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["released"])


def test_version_matches_pyproject_and_frontend_package():
    """One release number: a bump in version.json that misses a manifest fails here."""
    release = load_release()["version"]
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    assert pyproject is not None and pyproject.group(1) == release
    frontend = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert frontend["version"] == release


def test_version_endpoint_reports_release_and_placeholder_model():
    r = make().get("/version")
    assert r.status_code == 200
    body = r.json()
    assert {k: body[k] for k in RELEASE_KEYS} == load_release()
    assert body["commit"] == "unknown"
    assert body["model"]["placeholder"] is True and body["model"]["version"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_version_endpoint_is_public_even_in_password_mode():
    client = make(auth_mode="password", jwt_secret="test-secret")
    assert client.get("/me").status_code == 401  # real auth is on...
    assert client.get("/version").status_code == 200  # ...but /version needs no session


def test_fastapi_app_version_comes_from_version_json():
    app = create_app(settings=Settings(), repo=InMemoryRepository(), model=PlaceholderModel())
    assert app.version == load_release()["version"]


def test_commit_comes_from_render_env_and_is_shortened(monkeypatch):
    monkeypatch.setenv("RENDER_GIT_COMMIT", FULL_SHA)
    assert make().get("/version").json()["commit"] == "573732d"


def test_commit_falls_back_to_git_commit_var():
    assert commit_sha({"GIT_COMMIT": FULL_SHA.upper()}) == "573732d"


@pytest.mark.parametrize("junk", ["", "main", "573732", "$(whoami)", "573732d; rm -rf /", "g" * 40, "5" * 41])
def test_commit_ignores_anything_that_is_not_a_hex_sha(junk):
    assert commit_sha({"RENDER_GIT_COMMIT": junk}) == "unknown"


def test_load_release_never_raises(tmp_path):
    missing = tmp_path / "nope.json"
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    not_a_dict = tmp_path / "list.json"
    not_a_dict.write_text("[1, 2]", encoding="utf-8")
    partial = tmp_path / "partial.json"
    partial.write_text('{"version": "9.9.9"}', encoding="utf-8")
    for path in (missing, bad, not_a_dict):
        assert load_release(path) == dict.fromkeys(RELEASE_KEYS, "unknown")
    assert load_release(partial)["version"] == "9.9.9"
    assert load_release(partial)["name"] == "unknown"


def test_build_info_shape():
    info = build_info("v1", False, release=dict.fromkeys(RELEASE_KEYS, "x"), env={})
    assert info["model"] == {"version": "v1", "placeholder": False}
    assert info["commit"] == "unknown"
