"""Procrastinate PostgreSQL-backed background worker for SAAR v3.

Run natively (no Docker / Redis required):
    procrastinate --app=worker.tasks.app worker
"""
from __future__ import annotations

import logging
import procrastinate

from app.config import settings
from worker.ingest import process_s3_key

log = logging.getLogger("prodRag.tasks")


def _make_app() -> procrastinate.App:
    db_url = settings().database_url.strip()
    if db_url:
        connector = procrastinate.PsycopgConnector(conninfo=db_url)
    else:
        connector = procrastinate.SyncPsycopgConnector() if hasattr(procrastinate, "SyncPsycopgConnector") else None
    return procrastinate.App(connector=connector)


app = _make_app()


@app.task(name="saar.ingest_document", queue="ingest", retry=2)
def ingest_document_task(s3_key: str) -> dict:
    """Async background task to ingest an uploaded document."""
    log.info("Procrastinate processing s3_key=%s", s3_key)
    process_s3_key(s3_key)
    return {"status": "ready", "s3_key": s3_key}
