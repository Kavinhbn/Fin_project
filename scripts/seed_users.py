"""Create/update the fixed cast of demo accounts for AUTH_MODE=password. Run once per
environment, after init_db.py. This is a seed script, not a signup flow: see the plan's
rationale (small fixed cast for a graded demo, not a public product).

Reads SEED_<ROLE>_EMAIL / SEED_<ROLE>_NAME / SEED_<ROLE>_PASSWORD env vars for each of
clinician/viewer/admin; any role missing a password is skipped.

Usage: .venv\\Scripts\\python scripts\\seed_users.py
"""
from __future__ import annotations

import os
import sys
import uuid
from datetime import datetime, timezone

from dotenv import load_dotenv
from psycopg_pool import ConnectionPool

from api.passwords import hash_password
from api.users_store import PostgresUsersRepository
from common.schemas import User

load_dotenv()

ROLES = ("clinician", "viewer", "admin")


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "")
    if not database_url:
        print("DATABASE_URL is not set.", file=sys.stderr)
        raise SystemExit(1)

    pool = ConnectionPool(database_url, open=True, check=ConnectionPool.check_connection)
    users = PostgresUsersRepository(pool)
    created = 0
    for role in ROLES:
        prefix = f"SEED_{role.upper()}"
        password = os.environ.get(f"{prefix}_PASSWORD", "")
        if not password:
            continue
        email = os.environ.get(f"{prefix}_EMAIL", f"{role}@triad.demo")
        name = os.environ.get(f"{prefix}_NAME", role.capitalize())
        users.create_user(User(
            id=str(uuid.uuid4()),
            email=email,
            name=name,
            password_hash=hash_password(password),
            role=role,  # type: ignore[arg-type]
            created_at=datetime.now(timezone.utc),
        ))
        created += 1
        print(f"Seeded {role}: {email}")
    pool.close()
    if created == 0:
        print("No SEED_*_PASSWORD env vars were set - nothing to do.", file=sys.stderr)


if __name__ == "__main__":
    main()
