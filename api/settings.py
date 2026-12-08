"""Runtime settings read from environment variables (Render/Vercel inject these directly in
the deployed environment; locally, a .env file in the repo root - see .env.example - is loaded
if present. Never commit a real .env)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from dotenv import load_dotenv

from common.schemas import Role
from llm.nvidia_writer import parse_thinking

load_dotenv()


def _csv(name: str) -> frozenset[str]:
    return frozenset(v.strip().lower() for v in os.environ.get(name, "").split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    """`auth_mode='dev'` is for local work only; `iap` needs a GCP/IAP deployment; `password`
    is the real-login mode used on the free-tier (Render/Neon) deployment."""

    auth_mode: Literal["dev", "iap", "password"] = "dev"
    dev_role: Role = "clinician"
    dev_email: str = "dev@example.org"
    iap_audience: str = ""
    admin_emails: frozenset[str] = field(default_factory=frozenset)
    clinician_emails: frozenset[str] = field(default_factory=frozenset)
    cors_origins: tuple[str, ...] = ("http://localhost:5173",)
    rate_limit_per_min: int = 60
    database_url: str = ""
    jwt_secret: str = ""
    session_max_age_days: int = 7
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_s: float = 45.0
    groq_max_retries: int = 0
    groq_reasoning_effort: str = ""  # "" = do not send; else low|medium|high (gpt-oss models)
    # NVIDIA hosted API catalog (OpenAI-compatible); developer/evaluation use, see llm/nvidia_writer.py.
    nvidia_api_key: str = ""
    nvidia_model: str = "nvidia/nemotron-3-ultra-550b-a55b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_timeout_s: float = 60.0
    nvidia_json_mode: bool = True
    nvidia_enable_thinking: bool | None = None  # None = provider default
    # auto: groq if its key is set, else nvidia if its key is set, else the template.
    # groq | nvidia: that provider only (needs its key). chain: groq, then nvidia, then template.
    llm_provider: str = "auto"

    def __post_init__(self) -> None:
        if self.auth_mode == "iap" and not self.iap_audience:
            raise ValueError("IAP_AUDIENCE must be set when AUTH_MODE=iap")
        if self.auth_mode == "password" and not self.jwt_secret:
            raise ValueError("JWT_SECRET must be set when AUTH_MODE=password")
        if self.groq_timeout_s <= 0:
            raise ValueError("GROQ_TIMEOUT_S must be positive")
        if self.groq_max_retries < 0:
            raise ValueError("GROQ_MAX_RETRIES must be >= 0")
        if self.groq_reasoning_effort not in ("", "low", "medium", "high"):
            raise ValueError("GROQ_REASONING_EFFORT must be empty, low, medium or high")
        if self.nvidia_timeout_s <= 0:
            raise ValueError("NVIDIA_TIMEOUT_S must be positive")
        if self.llm_provider not in ("auto", "groq", "nvidia", "chain"):
            raise ValueError("LLM_PROVIDER must be auto, groq, nvidia or chain")

    @classmethod
    def from_env(cls) -> Settings:
        mode = os.environ.get("AUTH_MODE", "dev")
        if mode not in ("dev", "iap", "password"):
            raise ValueError("AUTH_MODE must be 'dev', 'iap' or 'password'")
        role = os.environ.get("DEV_ROLE", "clinician")
        if role not in ("clinician", "viewer", "admin"):
            raise ValueError("DEV_ROLE must be clinician, viewer or admin")
        origins = tuple(o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip())
        return cls(
            auth_mode=mode,  # type: ignore[arg-type]
            dev_role=role,  # type: ignore[arg-type]
            dev_email=os.environ.get("DEV_EMAIL", "dev@example.org"),
            iap_audience=os.environ.get("IAP_AUDIENCE", ""),
            admin_emails=_csv("ADMIN_EMAILS"),
            clinician_emails=_csv("CLINICIAN_EMAILS"),
            cors_origins=origins,
            rate_limit_per_min=int(os.environ.get("RATE_LIMIT_PER_MIN", "60")),
            database_url=os.environ.get("DATABASE_URL", ""),
            jwt_secret=os.environ.get("JWT_SECRET", ""),
            session_max_age_days=int(os.environ.get("SESSION_MAX_AGE_DAYS", "7")),
            groq_api_key=os.environ.get("GROQ_API_KEY", ""),
            groq_model=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
            groq_timeout_s=float(os.environ.get("GROQ_TIMEOUT_S", "45")),
            groq_max_retries=int(os.environ.get("GROQ_MAX_RETRIES", "0")),
            groq_reasoning_effort=os.environ.get("GROQ_REASONING_EFFORT", "").strip().lower(),
            nvidia_api_key=os.environ.get("NVIDIA_API_KEY", ""),
            nvidia_model=os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
            nvidia_base_url=os.environ.get("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"),
            nvidia_timeout_s=float(os.environ.get("NVIDIA_TIMEOUT_S", "60")),
            nvidia_json_mode=os.environ.get("NVIDIA_JSON_MODE", "1").strip().lower() not in ("0", "false", "no"),
            nvidia_enable_thinking=parse_thinking(os.environ.get("NVIDIA_ENABLE_THINKING", "")),
            llm_provider=os.environ.get("LLM_PROVIDER", "auto").strip().lower(),
        )
