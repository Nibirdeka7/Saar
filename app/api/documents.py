"""Document Upload, Web-Link Ingestion, and Artifact Listing APIs for SAAR v3."""
from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field

from app.api.projects import verify_project_access
from app.auth import Principal, get_current_user
from app.aws import presign_upload, save_object, using_s3
from app.config import settings
from app.db.mongo import (
    get_document_artifact,
    list_project_documents,
    register_document,
)
from app.db.postgres import audit, connection
from worker.ingest import process_s3_key
from worker.loaders import save_csv_document, save_local_upload
from worker.queue import app as procrastinate_app, ingest_document_job, ingest_web_url_job

log = logging.getLogger("prodRag.api.documents")

router = APIRouter(prefix="/api/documents", tags=["documents"])

ALLOWED_DOC_SUFFIXES = {".pdf", ".docx", ".md", ".txt", ".csv", ".png", ".jpg", ".jpeg", ".webp"}


class UploadRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=180)
    project_id: Optional[str] = None


class CompleteUploadRequest(BaseModel):
    document_id: uuid.UUID


class WebLinkRequest(BaseModel):
    project_id: str = Field(default="default", min_length=1, max_length=80)
    title: str = Field(min_length=1, max_length=200)
    url: str = Field(min_length=8, max_length=1000)


async def _defer_job(task, **kwargs) -> str:
    """Enqueue a Procrastinate job; return 'procrastinate' or 'inline_fallback'."""
    try:
        if procrastinate_app.connector is not None:
            async with procrastinate_app.open_async():
                await task.defer_async(**kwargs)
            return "procrastinate"
    except Exception as exc:
        log.warning("Procrastinate defer unavailable (%s); falling back to FastAPI background task.", exc)
    return "background_fallback"


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_multipart(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    project_id: str = Form("default"),
    p: Principal = Depends(get_current_user),
):
    """Multipart upload for PDF, DOCX, MD, TXT, CSV, or Images -> 201 Created + async job."""
    await verify_project_access(p, project_id)
    filename = Path(file.filename or "upload.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_DOC_SUFFIXES:
        raise HTTPException(
            status_code=400,
            detail="Allowed types: PDF, DOCX, MD, TXT, CSV, PNG, JPG, WEBP",
        )

    blob = await file.read()
    if len(blob) > settings().max_upload_bytes:
        raise HTTPException(status_code=413, detail="File exceeds max_upload_bytes")

    doc_id = str(uuid.uuid4())
    user_id = p.user_id or p.subject
    acl_groups = list(p.groups)

    if suffix == ".csv":
        record = await save_csv_document(
            doc_id=doc_id,
            tenant_id=p.tenant,
            project_id=project_id,
            user_id=user_id,
            filename=filename,
            content=blob,
        )
        with connection() as conn:
            audit(conn, p.subject, p.tenant, "csv_uploaded", {"document_id": doc_id, "project_id": project_id}, project_id=project_id)
        return {"document": record, "queued": False}

    local_path = save_local_upload(project_id, doc_id, filename, blob)
    s3_key = f"tenants/{p.tenant}/incoming/{doc_id}/v1{suffix}"
    if using_s3():
        save_object(s3_key, blob)

    file_type = "image" if suffix in {".png", ".jpg", ".jpeg", ".webp"} else suffix.lstrip(".")
    with connection() as conn:
        conn.execute(
            """INSERT INTO documents(id, tenant_id, project_id, file_type, title, owner_sub, allowed_groups, s3_key, status, current_version)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending', 1)""",
            (doc_id, p.tenant, project_id, file_type, filename, p.subject, acl_groups, s3_key),
        )
        audit(conn, p.subject, p.tenant, "upload_enqueued", {"document_id": doc_id, "project_id": project_id}, project_id=project_id)

    record = await register_document(
        document_id=doc_id,
        tenant_id=p.tenant,
        project_id=project_id,
        user_id=user_id,
        title=filename,
        file_type=file_type,
        status="pending",
        extra={"file_path": str(local_path)},
    )

    mode = await _defer_job(
        ingest_document_job,
        doc_id=doc_id,
        file_path=str(local_path),
        file_type=file_type,
        tenant_id=p.tenant,
        user_id=user_id,
        project_id=project_id,
        acl_groups=acl_groups,
    )
    if mode == "background_fallback":
        background_tasks.add_task(
            ingest_document_job,
            doc_id=doc_id,
            file_path=str(local_path),
            file_type=file_type,
            tenant_id=p.tenant,
            user_id=user_id,
            project_id=project_id,
            acl_groups=acl_groups,
        )

    return {"document": record, "queued": True, "queue_mode": mode}


@router.post("/web-link", status_code=status.HTTP_201_CREATED)
async def ingest_web_link(
    body: WebLinkRequest,
    background_tasks: BackgroundTasks,
    p: Principal = Depends(get_current_user),
):
    """Register a web URL and enqueue async clean scraping + Knowledge Graph ingestion."""
    await verify_project_access(p, body.project_id)
    if not body.url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    doc_id = str(uuid.uuid4())
    user_id = p.user_id or p.subject
    acl_groups = list(p.groups)

    record = await register_document(
        document_id=doc_id,
        tenant_id=p.tenant,
        project_id=body.project_id,
        user_id=user_id,
        title=body.title,
        file_type="web",
        status="pending",
        extra={"url": body.url},
    )

    mode = await _defer_job(
        ingest_web_url_job,
        doc_id=doc_id,
        url=body.url,
        tenant_id=p.tenant,
        user_id=user_id,
        project_id=body.project_id,
        acl_groups=acl_groups,
        title=body.title,
    )
    if mode == "background_fallback":
        background_tasks.add_task(
            ingest_web_url_job,
            doc_id=doc_id,
            url=body.url,
            tenant_id=p.tenant,
            user_id=user_id,
            project_id=body.project_id,
            acl_groups=acl_groups,
            title=body.title,
        )

    return {"document": record, "queued": True, "queue_mode": mode}


@router.post("/uploads")
async def create_upload(body: UploadRequest, p: Principal = Depends(get_current_user)):
    """Presigned S3 upload (or automatic local fallback) preserved for SAAR compatibility."""
    suffix = Path(body.filename).suffix.lower()
    if suffix not in ALLOWED_DOC_SUFFIXES:
        raise HTTPException(status_code=400, detail="Allowed types: PDF, DOCX, TXT, MD, CSV, PNG, JPG, WEBP")
    doc_id = str(uuid.uuid4())
    project_id = (body.project_id or p.project_id or "default").strip()
    await verify_project_access(p, project_id)
    key = f"tenants/{p.tenant}/incoming/{doc_id}/v1{suffix}"
    file_type = "image" if suffix in {".png", ".jpg", ".jpeg", ".webp"} else "document"
    with connection() as conn:
        conn.execute(
            """INSERT INTO documents(id, tenant_id, project_id, file_type, title, owner_sub, allowed_groups, s3_key, status, current_version)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'pending', 1)""",
            (doc_id, p.tenant, project_id, file_type, body.filename, p.subject, ["workspace"], key),
        )
        audit(conn, p.subject, p.tenant, "upload_requested", {"document_id": doc_id, "project_id": project_id}, project_id=project_id)
    upload_info = presign_upload(key, doc_id, "application/octet-stream")
    return {"document_id": doc_id, "project_id": project_id, **upload_info}


@router.put("/local-upload/{document_id}")
async def local_upload(document_id: uuid.UUID, request: Request, p: Principal = Depends(get_current_user)):
    with connection() as conn:
        row = conn.execute(
            "SELECT s3_key FROM documents WHERE id=%s AND tenant_id=%s",
            (document_id, p.tenant),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found")
    body = await request.body()
    if len(body) > settings().max_upload_bytes:
        raise HTTPException(status_code=413, detail="Upload exceeds max_upload_bytes")
    save_object(row["s3_key"], body)
    return {"saved": True, "document_id": str(document_id)}


@router.post("/complete")
def complete_upload(body: CompleteUploadRequest, p: Principal = Depends(get_current_user)):
    with connection() as conn:
        row = conn.execute(
            "SELECT s3_key, status FROM documents WHERE id=%s AND tenant_id=%s",
            (body.document_id, p.tenant),
        ).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found")
    if row["status"] == "ready":
        return {"status": "ready"}
    if row["status"] == "processing":
        raise HTTPException(status_code=409, detail="Already processing")
    try:
        process_s3_key(row["s3_key"])
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Ingestion failed. Check server logs and document status.") from exc
    return {"status": "ready"}


@router.get("")
async def list_documents(project_id: Optional[str] = None, p: Principal = Depends(get_current_user)):
    """List project documents from MongoDB with status, file_type, and cached report flags."""
    proj = (project_id or p.project_id or "default").strip()
    await verify_project_access(p, proj)
    mongo_docs = await list_project_documents(p.tenant, proj)

    if mongo_docs:
        enriched = []
        for d in mongo_docs:
            vg = d.get("visual_graph") or {}
            enriched.append({
                "id": d.get("document_id"),
                "document_id": d.get("document_id"),
                "title": d.get("title", ""),
                "status": d.get("status", "pending"),
                "file_type": d.get("file_type", "document"),
                "project_id": d.get("project_id", proj),
                "error_message": d.get("error_message", ""),
                "has_summary": bool(d.get("summary")),
                "has_study_guide": bool(d.get("study_guide")),
                "has_visual_graph": bool(vg.get("nodes")),
                "created_at": d.get("created_at") or d.get("updated_at", ""),
            })
        return {"documents": enriched}

    # Fallback to Postgres documents table for legacy records
    with connection() as conn:
        rows = conn.execute(
            """SELECT id, title, status, file_type, project_id, current_version, created_at, allowed_groups
               FROM documents
               WHERE tenant_id=%s AND (project_id=%s OR project_id='default')
                 AND (allowed_groups && %s::text[] OR owner_sub=%s)
               ORDER BY created_at DESC LIMIT 100""",
            (p.tenant, proj, list(p.groups), p.subject),
        ).fetchall()
    return {"documents": rows}


@router.get("/{document_id}/artifacts")
async def document_artifacts(document_id: uuid.UUID, p: Principal = Depends(get_current_user)):
    art = await get_document_artifact(str(document_id), p.tenant)
    if not art:
        raise HTTPException(status_code=404, detail="Document artifacts not found")
    return art
