"""Postgres implementation of the `Repository` Protocol (api/store.py). Same semantics as
`InMemoryRepository`, including compare-and-set version checks in `update()` - this is the
store used once DATABASE_URL is set (see api/settings.py, api/main.py::_default_app)."""
from __future__ import annotations

from psycopg_pool import ConnectionPool

from api.store import VersionConflict
from common.schemas import Assessment, AuditEntry, FeatureMode


class PostgresRepository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def next_id(self) -> str:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("UPDATE counters SET value = value + 1 WHERE name = 'assessment' RETURNING value")
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("counters row 'assessment' is missing - did init_db.py run?")
            return f"A-{1000 + row[0]}"

    def next_audit_id(self) -> str:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("UPDATE counters SET value = value + 1 WHERE name = 'audit' RETURNING value")
            row = cur.fetchone()
            if row is None:
                raise RuntimeError("counters row 'audit' is missing - did init_db.py run?")
            return f"E-{row[0]}"

    def add(self, a: Assessment) -> None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO assessments (id, mode, version, created_at, data) VALUES (%s, %s, %s, %s, %s)",
                (a.id, a.mode, a.version, a.created_at, a.model_dump_json()),
            )

    def get(self, assessment_id: str) -> Assessment | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT data FROM assessments WHERE id = %s", (assessment_id,))
            row = cur.fetchone()
            # psycopg3 auto-deserializes jsonb columns to dict, not a JSON string/bytes.
            return Assessment.model_validate(row[0]) if row else None

    def list_by_mode(self, mode: FeatureMode) -> list[Assessment]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT data FROM assessments WHERE mode = %s ORDER BY created_at DESC", (mode,))
            return [Assessment.model_validate(row[0]) for row in cur.fetchall()]

    def update(self, a: Assessment, expected_version: int) -> None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE assessments SET data = %s, version = %s WHERE id = %s AND version = %s",
                (a.model_dump_json(), a.version, a.id, expected_version),
            )
            if cur.rowcount != 1:
                raise VersionConflict(a.id)

    def add_audit(self, entry: AuditEntry) -> None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO audit_log (id, created_at, data) VALUES (%s, %s, %s)",
                (entry.id, entry.timestamp, entry.model_dump_json()),
            )

    def list_audit(self) -> list[AuditEntry]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT data FROM audit_log ORDER BY created_at DESC")
            return [AuditEntry.model_validate(row[0]) for row in cur.fetchall()]
