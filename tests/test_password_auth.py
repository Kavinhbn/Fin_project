import uuid
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.passwords import hash_password
from api.settings import Settings
from api.store import InMemoryRepository
from common.schemas import User
from models.placeholder import PlaceholderModel


class FakeUsersRepository:
    """In-memory stand-in for UsersRepository, same interface, no DB needed for these tests."""

    def __init__(self) -> None:
        self._by_email: dict[str, User] = {}

    def create_user(self, user: User) -> None:
        self._by_email[user.email.lower()] = user

    def get_by_email(self, email: str) -> User | None:
        return self._by_email.get(email.lower())

    def get_by_id(self, user_id: str) -> User | None:
        return next((u for u in self._by_email.values() if u.id == user_id), None)


@pytest.fixture()
def users() -> FakeUsersRepository:
    repo = FakeUsersRepository()
    repo.create_user(User(
        id=str(uuid.uuid4()), email="doc@triad.demo", name="Dr. Rao",
        password_hash=hash_password("correct-horse"), role="clinician", created_at=datetime.now(timezone.utc),
    ))
    return repo


@pytest.fixture()
def client(users: FakeUsersRepository) -> TestClient:
    # https base_url: the session cookie is Secure+SameSite=None (required for the real
    # cross-domain Vercel/Render deployment), and a plain-http test client would silently
    # drop it per cookie-jar rules.
    settings = Settings(auth_mode="password", jwt_secret="test-secret")
    app = create_app(settings=settings, repo=InMemoryRepository(), model=PlaceholderModel(), users=users)
    return TestClient(app, base_url="https://testserver")


def test_login_success_sets_cookie_and_me_works(client):
    r = client.post("/auth/login", json={"email": "doc@triad.demo", "password": "correct-horse"})
    assert r.status_code == 200
    assert r.json() == {"email": "doc@triad.demo", "name": "Dr. Rao", "role": "clinician"}
    assert client.get("/me").json()["role"] == "clinician"


def test_login_wrong_password_is_401_generic(client):
    r = client.post("/auth/login", json={"email": "doc@triad.demo", "password": "wrong"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid email or password"


def test_login_unknown_email_is_401_generic_not_404(client):
    r = client.post("/auth/login", json={"email": "nobody@triad.demo", "password": "x"})
    assert r.status_code == 401
    assert r.json()["detail"] == "Invalid email or password"


def test_me_without_session_is_401(client):
    assert client.get("/me").status_code == 401


def test_logout_clears_session(client):
    client.post("/auth/login", json={"email": "doc@triad.demo", "password": "correct-horse"})
    assert client.get("/me").status_code == 200
    client.post("/auth/logout")
    assert client.get("/me").status_code == 401


def test_role_gating_still_enforced_server_side(users):
    users.create_user(User(
        id=str(uuid.uuid4()), email="view@triad.demo", name="Examiner",
        password_hash=hash_password("pw"), role="viewer", created_at=datetime.now(timezone.utc),
    ))
    settings = Settings(auth_mode="password", jwt_secret="test-secret")
    app = create_app(settings=settings, repo=InMemoryRepository(), model=PlaceholderModel(), users=users)
    client = TestClient(app, base_url="https://testserver")
    client.post("/auth/login", json={"email": "view@triad.demo", "password": "pw"})
    assert client.post("/assessments", json={"input": {"age": 50, "sex": "male", "bmi": 28}}).status_code == 403


def test_login_404_outside_password_mode():
    c = TestClient(create_app(settings=Settings(), repo=InMemoryRepository(), model=PlaceholderModel()))
    assert c.post("/auth/login", json={"email": "x", "password": "y"}).status_code == 404


def test_password_mode_requires_jwt_secret():
    with pytest.raises(ValueError):
        Settings(auth_mode="password")
