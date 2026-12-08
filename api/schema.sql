-- Applied once per environment by scripts/init_db.py. Idempotent: safe to re-run.
-- Assessments and audit entries are stored as JSONB rather than normalized columns because
-- the Repository Protocol only ever does id lookups and a mode filter - a hand-rolled adapter
-- that mirrors the Pydantic schema's shape beats a parallel relational model that can drift
-- from common/schemas.py.

CREATE TABLE IF NOT EXISTS assessments (
    id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    version INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    data JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assessments_mode ON assessments (mode);

CREATE TABLE IF NOT EXISTS audit_log (
    id TEXT PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL,
    data JSONB NOT NULL
);

-- Replaces the in-memory repository's per-process counters; UPDATE ... RETURNING is atomic
-- under concurrent requests, which a Python-side counter is not once there is more than one
-- worker process.
CREATE TABLE IF NOT EXISTS counters (
    name TEXT PRIMARY KEY,
    value BIGINT NOT NULL DEFAULT 0
);
INSERT INTO counters (name, value) VALUES ('assessment', 0) ON CONFLICT DO NOTHING;
INSERT INTO counters (name, value) VALUES ('audit', 0) ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('clinician', 'viewer', 'admin')),
    created_at TIMESTAMPTZ NOT NULL
);
