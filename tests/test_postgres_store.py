"""Contract tests for PostgresRepository against a real database. Skipped unless
DATABASE_URL_TEST is set (CI without a Postgres instance just skips these).

These exist because the in-memory/Postgres implementations can silently diverge on exactly
the kind of thing unit tests against a mock would never catch: psycopg3 auto-deserializes
jsonb columns to dict (not str), so model_validate_json(row[0]) looks correct by inspection
but raises a ValidationError on first real read - only caught by hitting a real database.
"""
from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone

import pytest

psycopg_pool = pytest.importorskip("psycopg_pool")

from api.store import VersionConflict  # noqa: E402
from common.schemas import (  # noqa: E402
    Assessment,
    AuditEntry,
    CvdPathways,
    DiseaseExplanation,
    DiseaseRisk,
    PatientInput,
)

DATABASE_URL_TEST = os.environ.get("DATABASE_URL_TEST", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL_TEST, reason="DATABASE_URL_TEST not set")


def _assessment(id_: str, mode: str = "strict") -> Assessment:
    return Assessment(
        id=id_, version=1, created_at=datetime.now(timezone.utc), created_by="test@example.org",
        mode=mode,  # type: ignore[arg-type]
        input=PatientInput(age=50, sex="female", bmi=27),
        risks={
            "diabetes": DiseaseRisk(probability=0.2, level="low"),
            "hypertension": DiseaseRisk(probability=0.3, level="moderate"),
            "cvd": DiseaseRisk(probability=0.1, level="low"),
        },
        explanation={
            "diabetes": DiseaseExplanation(positive=[], negative=[]),
            "hypertension": DiseaseExplanation(positive=[], negative=[]),
            "cvd": DiseaseExplanation(positive=[], negative=[]),
        },
        cvd_pathways=CvdPathways(direct=1.0, via_diabetes=0.0, via_hypertension=0.0),
        model_version="test", disclaimer="x",
    )


@pytest.fixture()
def repo():
    from psycopg_pool import ConnectionPool

    from api.postgres_store import PostgresRepository

    pool = ConnectionPool(DATABASE_URL_TEST, open=True, check=ConnectionPool.check_connection)
    yield PostgresRepository(pool)
    pool.close()


def test_add_and_get_round_trip(repo):
    a = _assessment(f"TEST-{uuid.uuid4().hex[:8]}")
    repo.add(a)
    fetched = repo.get(a.id)
    assert fetched is not None
    assert fetched.id == a.id
    assert fetched.risks["diabetes"].probability == 0.2


def test_get_unknown_id_returns_none(repo):
    assert repo.get(f"TEST-{uuid.uuid4().hex[:8]}") is None


def test_list_by_mode_filters_and_round_trips(repo):
    strict_id = f"TEST-{uuid.uuid4().hex[:8]}"
    full_id = f"TEST-{uuid.uuid4().hex[:8]}"
    repo.add(_assessment(strict_id, "strict"))
    repo.add(_assessment(full_id, "full"))
    strict_ids = {a.id for a in repo.list_by_mode("strict")}
    full_ids = {a.id for a in repo.list_by_mode("full")}
    assert strict_id in strict_ids and strict_id not in full_ids
    assert full_id in full_ids and full_id not in strict_ids


def test_update_cas_succeeds_on_matching_version_and_conflicts_otherwise(repo):
    a = _assessment(f"TEST-{uuid.uuid4().hex[:8]}")
    repo.add(a)
    updated = a.model_copy(update={"version": 2})
    repo.update(updated, expected_version=1)
    assert repo.get(a.id).version == 2
    with pytest.raises(VersionConflict):
        repo.update(a.model_copy(update={"version": 3}), expected_version=1)


def test_audit_add_and_list_round_trips(repo):
    entry = AuditEntry(
        id=f"TEST-E-{uuid.uuid4().hex[:8]}", timestamp=datetime.now(timezone.utc),
        user="test@example.org", model_version="test", input_hash="abcd1234abcd1234", verifier="passed",
    )
    repo.add_audit(entry)
    assert any(e.id == entry.id for e in repo.list_audit())


def test_next_id_and_next_audit_id_are_monotonic(repo):
    first = repo.next_id()
    second = repo.next_id()
    assert first != second
    first_audit = repo.next_audit_id()
    second_audit = repo.next_audit_id()
    assert first_audit != second_audit
