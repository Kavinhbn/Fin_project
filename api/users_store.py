"""User lookup/creation for AUTH_MODE=password. Accounts are seeded (scripts/seed_users.py),
not self-registered - see the plan's rationale: this is a graded demo with a small fixed cast,
not a public product, so a signup flow would add attack surface for no payoff."""
from __future__ import annotations

from typing import Protocol

from psycopg_pool import ConnectionPool

from common.schemas import User


class UsersRepository(Protocol):
    def create_user(self, user: User) -> None: ...
    def get_by_email(self, email: str) -> User | None: ...
    def get_by_id(self, user_id: str) -> User | None: ...


class PostgresUsersRepository:
    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def create_user(self, user: User) -> None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (id, email, name, password_hash, role, created_at) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (email) DO UPDATE SET name = EXCLUDED.name, "
                "password_hash = EXCLUDED.password_hash, role = EXCLUDED.role",
                (user.id, user.email.lower(), user.name, user.password_hash, user.role, user.created_at),
            )

    def get_by_email(self, email: str) -> User | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, name, password_hash, role, created_at FROM users WHERE email = %s",
                (email.lower(),),
            )
            row = cur.fetchone()
            return self._row(row) if row else None

    def get_by_id(self, user_id: str) -> User | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT id, email, name, password_hash, role, created_at FROM users WHERE id = %s",
                (user_id,),
            )
            row = cur.fetchone()
            return self._row(row) if row else None

    @staticmethod
    def _row(row: tuple) -> User:
        return User(id=row[0], email=row[1], name=row[2], password_hash=row[3], role=row[4], created_at=row[5])
