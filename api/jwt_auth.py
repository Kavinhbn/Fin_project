"""Self-issued session JWTs for AUTH_MODE=password (HS256: this process is both issuer and
verifier, so a symmetric secret is sufficient - no key-pair management needed)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import jwt

from common.schemas import Role

ALGORITHM = "HS256"


class SessionUser:
    def __init__(self, user_id: str, email: str, name: str, role: Role) -> None:
        self.user_id = user_id
        self.email = email
        self.name = name
        self.role = role


def issue_session_jwt(user_id: str, email: str, name: str, role: Role, secret: str, max_age_days: int) -> str:
    now = datetime.now(timezone.utc)
    payload: dict[str, Any] = {
        "sub": user_id,
        "email": email,
        "name": name,
        "role": role,
        "iat": now,
        "exp": now + timedelta(days=max_age_days),
    }
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def verify_session_jwt(token: str, secret: str) -> SessionUser:
    """Raises jwt.PyJWTError on any invalid/expired/tampered token."""
    claims = jwt.decode(token, secret, algorithms=[ALGORITHM])
    role = claims["role"]
    if role not in ("clinician", "viewer", "admin"):
        raise jwt.InvalidTokenError("unknown role in token")
    return SessionUser(user_id=claims["sub"], email=claims["email"], name=claims["name"], role=role)
