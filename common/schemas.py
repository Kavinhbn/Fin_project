"""Domain schemas shared by the API, models and LLM layers (mirrors frontend/src/api/types.ts)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from common.config import CLINICAL_RANGES as R
from common.config import EDUCATION_OPTIONS, RACE_ETHNICITY_OPTIONS

Disease = Literal["diabetes", "hypertension", "cvd"]
Level = Literal["low", "moderate", "high", "uncertain", "not_assessed"]
Role = Literal["clinician", "viewer", "admin"]
FeatureMode = Literal["strict", "full"]


def _f(name: str, required: bool = False):
    lo, hi = R[name]
    return Field(... if required else None, ge=lo, le=hi)


def _cat(options: dict[int, str]):
    return Field(None, ge=min(options), le=max(options))


class PatientInput(BaseModel):
    """Routine checkup inputs. Optional labs may be omitted (model handles missing values)."""

    age: float = _f("age", True)
    sex: Literal["male", "female"]
    bmi: float = _f("bmi", True)
    sbp: float | None = _f("sbp")
    dbp: float | None = _f("dbp")
    fasting_glucose: float | None = _f("fasting_glucose")
    hba1c: float | None = _f("hba1c")
    total_cholesterol: float | None = _f("total_cholesterol")
    hdl: float | None = _f("hdl")
    ldl: float | None = _f("ldl")
    triglycerides: float | None = _f("triglycerides")
    smoker: bool | None = None
    # Socioeconomic and lifestyle fields: optional, improve accuracy when available (see
    # data_preprocessing/nhanes.py recode()), never required so the form still works without them.
    race_ethnicity: int | None = _cat(RACE_ETHNICITY_OPTIONS)
    education: int | None = _cat(EDUCATION_OPTIONS)
    income_ratio: float | None = _f("income_ratio")
    vigorous_activity: bool | None = None
    # Extended inputs: family history and a routine lab panel. All optional; each one measurably improves
    # accuracy when available (see PROJECT_PLAN.md) and none of them defines a label.
    family_history_heart_attack: bool | None = None
    family_history_diabetes: bool | None = None
    pulse: float | None = _f("pulse")
    creatinine: float | None = _f("creatinine")
    uric_acid: float | None = _f("uric_acid")
    alt: float | None = _f("alt")
    ast: float | None = _f("ast")
    ggt: float | None = _f("ggt")
    albumin: float | None = _f("albumin")
    bun: float | None = _f("bun")
    wbc: float | None = _f("wbc")
    hemoglobin: float | None = _f("hemoglobin")
    platelets: float | None = _f("platelets")
    rdw: float | None = _f("rdw")
    urine_acr: float | None = _f("urine_acr")
    # Existing diagnosis, for the screening estimate only (NOT model inputs): False = a doctor has not told them and they take no
    # medicine for it; True or None = no screening estimate for that disease.
    known_diabetes: bool | None = None
    known_hypertension: bool | None = None
    # Not a model input: True only adds the 'not validated in pregnancy' notice.
    pregnant: bool | None = None

    @field_validator("dbp")
    @classmethod
    def _dbp_below_sbp(cls, value: float | None, info) -> float | None:
        sbp = info.data.get("sbp")
        if value is not None and sbp is not None and sbp <= value:
            raise ValueError("sbp must be greater than dbp")
        return value


class DiseaseRisk(BaseModel):
    probability: float = Field(ge=0, le=1)
    ci: tuple[float, float] | None = None
    level: Level
    uncertain: bool = False  # conformal set contains both classes: the model abstains


class Driver(BaseModel):
    feature: str
    value: str
    contribution: float


class DiseaseExplanation(BaseModel):
    positive: list[Driver]
    negative: list[Driver]


class CvdPathways(BaseModel):
    direct: float
    via_diabetes: float
    via_hypertension: float


class ModelOutput(BaseModel):
    risks: dict[Disease, DiseaseRisk]
    explanation: dict[Disease, DiseaseExplanation]
    cvd_pathways: CvdPathways
    # Chance that measurement would find a so-far undiagnosed disease (screening model); only for diseases the adult does not know they have.
    screening: dict[str, float] = Field(default_factory=dict)
    # True when the strict model's uncertain sets were recalibrated for the blank input groups.
    uncertainty_adjusted_for_blanks: bool = False


class NoteSection(BaseModel):
    title: str
    body: str


class FlaggedClaim(BaseModel):
    claim: str
    reason: str


class VerifierResult(BaseModel):
    checked: int
    passed: int
    flagged: list[FlaggedClaim]


class Note(BaseModel):
    sections: list[NoteSection]
    generated_at: datetime
    verifier: VerifierResult
    reviewed_by: str | None = None
    # Who produced the claims: "template", "groq:<model>", "nvidia:<model>", or "template-fallback" when the LLM
    # was configured but failed. Defaults keep notes stored before this field existed readable.
    writer: str = "template"


class Assessment(BaseModel):
    id: str
    version: int
    created_at: datetime
    created_by: str
    mode: FeatureMode
    input: PatientInput
    risks: dict[Disease, DiseaseRisk]
    explanation: dict[Disease, DiseaseExplanation]
    cvd_pathways: CvdPathways
    model_version: str
    disclaimer: str
    note: Note | None = None
    # Groups of inputs the clinic left blank (all inputs of the group missing) and the matching caution; empty for complete records.
    blank_input_groups: list[str] = Field(default_factory=list)
    completeness_note: str | None = None
    screening: dict[str, float] = Field(default_factory=dict)
    screening_note: str | None = None
    pregnancy_note: str | None = None


class Me(BaseModel):
    email: str
    name: str
    role: Role


class User(BaseModel):
    """A row in the `users` table (password auth only; dev/iap modes never persist users)."""

    id: str
    email: str
    name: str
    password_hash: str
    role: Role
    created_at: datetime


class AuditEntry(BaseModel):
    id: str
    timestamp: datetime
    user: str
    model_version: str
    input_hash: str
    verifier: Literal["passed", "flagged", "not_run"]


class CreateAssessmentRequest(BaseModel):
    input: PatientInput
    mode: FeatureMode = "strict"


class ReviewRequest(BaseModel):
    version: int


class RiskResponse(BaseModel):
    """Joint risk vector plus mandatory disclaimer."""

    diabetes: float = Field(ge=0, le=1)
    hypertension: float = Field(ge=0, le=1)
    cvd: float = Field(ge=0, le=1)
    model_version: str
    disclaimer: str


class Metric(BaseModel):
    label: str
    value: float
    ci: tuple[float, float]


class SubgroupRow(BaseModel):
    group: str
    n: int
    auroc: float
    ece: float


class BaselineRow(BaseModel):
    model: str
    diabetes: float
    hypertension: float
    cvd: float


class CalibrationPoint(BaseModel):
    predicted: float
    observed: float


class ModelCard(BaseModel):
    """Evaluation summary served by /model/card. Built only from real held-out results."""

    model_version: str
    mode: FeatureMode
    metrics: list[Metric]
    calibration: list[CalibrationPoint]
    subgroups: list[SubgroupRow]
    baselines: list[BaselineRow]
