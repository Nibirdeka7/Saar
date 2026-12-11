"""PostgreSQL + pgvector connection pool and audit helpers."""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from typing import Optional

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings

log = logging.getLogger("prodRag.postgres")

_pool: Optional[ConnectionPool] = None


def get_pool() -> ConnectionPool:
    """Return a module-level cached ConnectionPool so queries never reconnect per request."""
    global _pool
    if _pool is None:
        url = settings().database_url.strip()
        if not url:
            raise RuntimeError("DATABASE_URL is missing from .env")
        _pool = ConnectionPool(
            conninfo=url,
            min_size=1,
            max_size=10,
            timeout=15.0,
            kwargs={"row_factory": dict_row, "connect_timeout": 10},
        )
    return _pool


@contextmanager
def connection():
    """Yield a pooled PostgreSQL connection with dict_row enabled."""
    pool = get_pool()
    with pool.connection() as conn:
        yield conn


def audit(conn, actor: str, tenant: str, action: str, detail: dict, project_id: str = "default") -> None:
    """Record an audit event in PostgreSQL."""
    conn.execute(
        "INSERT INTO audit_events (actor, tenant_id, project_id, action, detail) VALUES (%s, %s, %s, %s, %s)",
        (actor, tenant, project_id, action, json.dumps(detail)),
    )


def verify_postgres() -> dict:
    """Verify PostgreSQL connectivity and pgvector extension."""
    with connection() as conn:
        db_name = conn.execute("SELECT current_database() AS db").fetchone()["db"]
        vec = conn.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'").fetchone()
    return {"connected": True, "database": db_name, "pgvector": bool(vec)}


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None
