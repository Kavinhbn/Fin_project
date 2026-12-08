"""Helpers shared by the evaluation scripts (synthetic patients, model loading, assessments)."""
from __future__ import annotations

import random
from datetime import datetime, timezone

import _bootstrap  # noqa: F401  (repo root on sys.path)

from common.config import DISCLAIMER
from common.schemas import Assessment, FeatureMode, PatientInput
from models.base import RiskModel
from models.placeholder import PlaceholderModel
from models.trained import TrainedRiskModel


def load_model() -> tuple[RiskModel, bool]:
    trained = TrainedRiskModel.load()
    if trained is not None:
        return trained, False
    return PlaceholderModel(), True


def random_patient(rng: random.Random) -> PatientInput:
    """Spans a realistic range of routine-checkup presentations, including missing optional
    labs (reflects real clinical data entry - not every field is always available)."""
    age = rng.uniform(25, 85)
    sex = rng.choice(["male", "female"])
    bmi = rng.uniform(18, 45)
    has_labs = rng.random() > 0.15
    return PatientInput(
        age=round(age, 1), sex=sex, bmi=round(bmi, 1),
        sbp=round(rng.uniform(95, 185)) if has_labs else None,
        dbp=round(rng.uniform(55, 110)) if has_labs else None,
        fasting_glucose=round(rng.uniform(75, 220)) if has_labs else None,
        hba1c=round(rng.uniform(4.8, 9.5), 1) if has_labs else None,
        total_cholesterol=round(rng.uniform(140, 280)) if has_labs else None,
        hdl=round(rng.uniform(28, 75)) if has_labs else None,
        ldl=round(rng.uniform(70, 190)) if has_labs else None,
        triglycerides=round(rng.uniform(60, 320)) if has_labs else None,
        smoker=rng.choice([True, False, None]),
    )


def build_assessment(model: RiskModel, patient_id: str, patient: PatientInput, mode: FeatureMode) -> Assessment:
    out = model.predict(patient, mode)
    return Assessment(
        id=patient_id, version=1, created_at=datetime.now(timezone.utc), created_by="eval@triad.demo",
        mode=mode, input=patient, risks=out.risks, explanation=out.explanation,
        cvd_pathways=out.cvd_pathways, model_version=model.version, disclaimer=DISCLAIMER,
    )
