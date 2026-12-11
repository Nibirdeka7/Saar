"""Procrastinate PostgreSQL-backed async background job queue (Zero Redis / Zero Docker)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import anyio
import procrastinate

from app.config import settings
from app.db.mongo import set_document_status
from app.db.postgres import audit, connection
from worker.ingest import ingest_document_from_bytes, ingest_web_url

log = logging.getLogger("prodRag.queue")


def _make_app() -> procrastinate.App:
    db_url = settings().database_url.strip()
    if db_url:
        connector = procrastinate.PsycopgConnector(conninfo=db_url)
    else:
        connector = None
    return procrastinate.App(connector=connector)


app = _make_app()


@app.task(name="saar.ingest_document_job", queue="ingest", retry=2)
async def ingest_document_job(
    doc_id: str,
    file_path: str,
    file_type: str,
    tenant_id: str,
    user_id: str,
    project_id: str,
    acl_groups: List[str],
) -> dict:
    """Async Procrastinate job for multimodal document + Knowledge Graph ingestion."""
    await set_document_status(doc_id, tenant_id, "processing")
    try:
        path = Path(file_path)
        blob = path.read_bytes()
        suffix = path.suffix.lower() or f".{file_type.lstrip('.')}"
        stats = await anyio.to_thread.run_sync(
            lambda: ingest_document_from_bytes(
                doc_id=doc_id,
                title=path.name.split("_", 1)[-1] if "_" in path.name else path.name,
                blob=blob,
                suffix=suffix,
                tenant_id=tenant_id,
                user_id=user_id,
                project_id=project_id,
                acl_groups=acl_groups,
            )
        )
        with connection() as conn:
            conn.execute("UPDATE documents SET status='ready' WHERE id=%s", (doc_id,))
            audit(conn, user_id, tenant_id, "ingest_completed", stats, project_id=project_id)
        return {"status": "completed", **stats}
    except Exception as exc:
        log.exception("ingest_document_job failed for doc_id=%s", doc_id)
        await set_document_status(doc_id, tenant_id, "failed", error_message=str(exc))
        with connection() as conn:
            conn.execute("UPDATE documents SET status='failed' WHERE id=%s", (doc_id,))
        raise


@app.task(name="saar.ingest_web_url_job", queue="ingest", retry=2)
async def ingest_web_url_job(
    doc_id: str,
    url: str,
    tenant_id: str,
    user_id: str,
    project_id: str,
    acl_groups: List[str],
    title: str = "",
) -> dict:
    """Async Procrastinate job for clean web URL + Knowledge Graph ingestion."""
    await set_document_status(doc_id, tenant_id, "processing")
    try:
        stats = await anyio.to_thread.run_sync(
            lambda: ingest_web_url(
                doc_id=doc_id,
                url=url,
                tenant_id=tenant_id,
                user_id=user_id,
                project_id=project_id,
                acl_groups=acl_groups,
                title=title or url,
            )
        )
        with connection() as conn:
            audit(conn, user_id, tenant_id, "web_ingest_completed", stats, project_id=project_id)
        return {"status": "completed", **stats}
    except Exception as exc:
        log.exception("ingest_web_url_job failed for doc_id=%s", doc_id)
        await set_document_status(doc_id, tenant_id, "failed", error_message=str(exc))
        raise
