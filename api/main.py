"""FastAPI application. Run locally: `uvicorn api.main:app --reload` (dev auth, in-memory store)."""
from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api import service
from api.auth import (
    DEV_NAME_COOKIE,
    DEV_ROLE_COOKIE,
    SESSION_COOKIE,
    JwtVerifier,
    authenticate,
    verify_iap_jwt,
)
from api.jwt_auth import issue_session_jwt
from api.passwords import verify_password
from api.ratelimit import RateLimiter
from api.settings import Settings
from api.store import InMemoryRepository, Repository
from api.users_store import PostgresUsersRepository, UsersRepository
from api.version import build_info, load_release
from api.writers import build_note_writer
from common.config import DISCLAIMER
from common.schemas import (
    Assessment,
    AuditEntry,
    CreateAssessmentRequest,
    FeatureMode,
    Me,
    ModelCard,
    ReviewRequest,
)
from llm.note import NoteWriter
from models.base import RiskModel
from models.placeholder import PlaceholderModel
from models.trained import TrainedRiskModel

log = logging.getLogger("api")

class DevLoginRequest(BaseModel):
    """Dev-mode-only identity switch (see /auth/dev-login). Must be module-level: with
    `from __future__ import annotations`, FastAPI can't resolve a class defined inside a
    function as a request-body type — it silently falls back to treating it as a query param."""

    name: str
    role: str


class LoginRequest(BaseModel):
    email: str
    password: str


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def create_app(
    settings: Settings | None = None,
    repo: Repository | None = None,
    model: RiskModel | None = None,
    writer: NoteWriter | None = None,
    jwt_verifier: JwtVerifier = verify_iap_jwt,
    users: UsersRepository | None = None,
) -> FastAPI:
    """Application factory; every dependency is injectable for tests."""
    cfg = settings or Settings.from_env()
    store: Repository = repo or InMemoryRepository()
    risk_model: RiskModel = model or TrainedRiskModel.load() or PlaceholderModel()
    limiter = RateLimiter(cfg.rate_limit_per_min)

    release = load_release()
    app = FastAPI(title="Triad API", version=release["version"],
                  docs_url="/docs" if cfg.auth_mode == "dev" else None, redoc_url=None)
    app.add_middleware(CORSMiddleware, allow_origins=list(cfg.cors_origins), allow_credentials=True,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Dev-Role"])

    @app.middleware("http")
    async def harden(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request_id = request.headers.get("x-request-id", str(uuid.uuid4()))
        response = await call_next(request)
        for k, v in SECURITY_HEADERS.items():
            response.headers[k] = v
        response.headers["X-Request-ID"] = request_id
        return response

    def current_user(request: Request) -> Me:
        user = authenticate(request, cfg, jwt_verifier)
        limiter.check(user.email)
        return user

    def writer_user(user: Me = Depends(current_user)) -> Me:
        if user.role == "viewer":
            raise HTTPException(status_code=403, detail="Your role is read-only.")
        return user

    def admin_user(user: Me = Depends(current_user)) -> Me:
        if user.role != "admin":
            raise HTTPException(status_code=403, detail="The audit log is available to administrators only.")
        return user

    def _translate(exc: Exception) -> HTTPException:
        if isinstance(exc, service.NotFound):
            return HTTPException(status_code=404, detail="Assessment not found")
        if isinstance(exc, service.Conflict):
            return HTTPException(status_code=409, detail=str(exc))
        if isinstance(exc, service.Invalid):
            return HTTPException(status_code=404, detail=str(exc))
        raise exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/version")
    def version() -> dict[str, Any]:
        """Public (no auth), like /health: the release from version.json, the deployed git commit,
        and whether the trained model loaded or the placeholder is serving."""
        return build_info(risk_model.version, risk_model.is_placeholder, release=release)

    @app.get("/auth/config")
    def auth_config() -> dict[str, str]:
        """Public (no auth): tells the UI whether the dev-only 'switch role' control applies."""
        return {"mode": cfg.auth_mode}

    @app.post("/auth/dev-login", response_model=Me)
    def dev_login(body: DevLoginRequest, response: Response) -> Me:
        """Dev mode only: sets an identity cookie so the UI can switch role without editing a
        URL or a header by hand. Refuses outright in iap mode — there is no real login here."""
        if cfg.auth_mode != "dev":
            raise HTTPException(status_code=404, detail="Not available outside dev mode")
        if body.role not in ("clinician", "viewer", "admin"):
            raise HTTPException(status_code=422, detail="role must be clinician, viewer or admin")
        name = body.name.strip()[:60] or "Dev User"
        response.set_cookie(DEV_ROLE_COOKIE, body.role, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 30)
        response.set_cookie(DEV_NAME_COOKIE, name, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 30)
        return Me(email=cfg.dev_email, name=name, role=body.role)  # type: ignore[arg-type]

    @app.post("/auth/login", response_model=Me)
    def login(body: LoginRequest, response: Response) -> Me:
        """Real login for AUTH_MODE=password: checks the seeded users table, issues a signed
        session JWT in an httpOnly cookie. Generic failure message - no user-enumeration hints."""
        if cfg.auth_mode != "password":
            raise HTTPException(status_code=404, detail="Not available outside password mode")
        if users is None:
            raise HTTPException(status_code=503, detail="No user store configured")
        account = users.get_by_email(body.email)
        if account is None or not verify_password(body.password, account.password_hash):
            raise HTTPException(status_code=401, detail="Invalid email or password")
        token = issue_session_jwt(account.id, account.email, account.name, account.role, cfg.jwt_secret, cfg.session_max_age_days)
        response.set_cookie(
            SESSION_COOKIE, token, httponly=True, secure=True, samesite="none",
            max_age=60 * 60 * 24 * cfg.session_max_age_days,
        )
        return Me(email=account.email, name=account.name, role=account.role)

    @app.post("/auth/logout")
    def logout(response: Response) -> dict[str, bool]:
        response.delete_cookie(SESSION_COOKIE, secure=True, samesite="none")
        return {"ok": True}

    @app.get("/me", response_model=Me)
    def me(user: Me = Depends(current_user)) -> Me:
        return user

    @app.get("/disclaimer")
    def disclaimer(_: Me = Depends(current_user)) -> dict[str, str | None]:
        if risk_model.is_placeholder:
            notice: str | None = "Placeholder model: estimates are not clinically valid and are for interface testing only."
        else:
            notice = getattr(risk_model, "notice", None)
        return {"disclaimer": DISCLAIMER, "notice": notice}

    @app.post("/assessments", response_model=Assessment, status_code=201)
    def create(req: CreateAssessmentRequest, user: Me = Depends(writer_user)) -> Assessment:
        return service.create_assessment(store, risk_model, user, req)

    @app.get("/assessments", response_model=list[Assessment])
    def list_assessments(mode: FeatureMode = Query("strict"), _: Me = Depends(current_user)) -> list[Assessment]:
        return store.list_by_mode(mode)

    @app.get("/assessments/{assessment_id}", response_model=Assessment)
    def get_assessment(assessment_id: str, _: Me = Depends(current_user)) -> Assessment:
        found = store.get(assessment_id)
        if found is None:
            raise HTTPException(status_code=404, detail="Assessment not found")
        return found

    @app.post("/assessments/{assessment_id}/note", response_model=Assessment)
    def note(assessment_id: str, user: Me = Depends(writer_user)) -> Assessment:
        try:
            return service.generate_note(store, user, assessment_id, writer)
        except (service.NotFound, service.Conflict, service.Invalid) as exc:
            raise _translate(exc) from exc

    @app.post("/assessments/{assessment_id}/review", response_model=Assessment)
    def review(assessment_id: str, body: ReviewRequest, user: Me = Depends(writer_user)) -> Assessment:
        try:
            return service.review_note(store, user, assessment_id, body.version)
        except (service.NotFound, service.Conflict, service.Invalid) as exc:
            raise _translate(exc) from exc

    @app.get("/model/card")
    def model_card(mode: FeatureMode = Query("strict"), _: Me = Depends(current_user)) -> ModelCard:
        # A card is served only from a real evaluated model; never invent metrics.
        card = getattr(risk_model, "card", None)
        if risk_model.is_placeholder or card is None:
            raise HTTPException(status_code=404, detail="No evaluated model is registered yet.")
        return card(mode)

    @app.get("/audit", response_model=list[AuditEntry])
    def audit(_: Me = Depends(admin_user)) -> list[AuditEntry]:
        return store.list_audit()

    return app


def _default_app() -> FastAPI:
    cfg = Settings.from_env()
    repo: Repository | None = None
    users: UsersRepository | None = None
    if cfg.database_url:
        from psycopg_pool import ConnectionPool

        from api.postgres_store import PostgresRepository

        # check=check_connection: Neon (and poolers like it) close idle connections server-side
        # (e.g. on compute auto-suspend); without this, the pool can hand out a dead connection
        # and every query on it fails with "SSL connection has been closed unexpectedly". This
        # validates (and transparently reconnects) a connection before it's handed out.
        pool = ConnectionPool(cfg.database_url, open=True, check=ConnectionPool.check_connection)
        repo = PostgresRepository(pool)
        users = PostgresUsersRepository(pool)

    writer = build_note_writer(cfg)

    return create_app(settings=cfg, repo=repo, writer=writer, users=users)


app = _default_app()
