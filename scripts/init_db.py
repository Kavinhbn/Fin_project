"""Apply api/schema.sql to DATABASE_URL. Idempotent - run once per environment (local, Render),
never on app boot (avoids a race if multiple instances start at once).

Usage: .venv\\Scripts\\python scripts\\init_db.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    database_url = os.environ.get("DATABASE_URL", "")
    if not database_url:
        print("DATABASE_URL is not set.", file=sys.stderr)
        raise SystemExit(1)
    schema = (Path(__file__).resolve().parent.parent / "api" / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(database_url, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(schema)
    print("Schema applied.")


if __name__ == "__main__":
    main()
