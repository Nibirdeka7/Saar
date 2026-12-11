"""MongoDB-Cached Long-Document Reports API (Summary, Study Guide, Visual Mind Map)."""
from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.api.projects import verify_project_access
from app.auth import Principal, get_current_user
from app.db.mongo import get_document_artifact, update_document_report_field
from app.reports.map_reduce import (
    generate_study_guide,
    generate_summary,
    generate_visual_graph,
)

router = APIRouter(prefix="/api/reports", tags=["reports"])


class ReportGenerateRequest(BaseModel):
    project_id: str = Field(default="default", min_length=1, max_length=80)
    force_regenerate: bool = False


@router.post("/{doc_id}/summary")
async def create_or_get_summary(
    doc_id: str,
    body: ReportGenerateRequest = ReportGenerateRequest(),
    p: Principal = Depends(get_current_user),
):
    await verify_project_access(p, body.project_id)
    art = await get_document_artifact(doc_id, p.tenant)
    if art and art.get("summary") and not body.force_regenerate:
        return {"doc_id": doc_id, "summary": art["summary"], "cached": True}

    try:
        summary = await generate_summary(doc_id, p.tenant, body.project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    await update_document_report_field(doc_id, p.tenant, body.project_id, "summary", summary)
    return {"doc_id": doc_id, "summary": summary, "cached": False}


@router.post("/{doc_id}/study-guide")
async def create_or_get_study_guide(
    doc_id: str,
    body: ReportGenerateRequest = ReportGenerateRequest(),
    p: Principal = Depends(get_current_user),
):
    await verify_project_access(p, body.project_id)
    art = await get_document_artifact(doc_id, p.tenant)
    if art and art.get("study_guide") and not body.force_regenerate:
        return {"doc_id": doc_id, "study_guide": art["study_guide"], "cached": True}

    try:
        guide = await generate_study_guide(doc_id, p.tenant, body.project_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    await update_document_report_field(doc_id, p.tenant, body.project_id, "study_guide", guide)
    return {"doc_id": doc_id, "study_guide": guide, "cached": False}


@router.post("/{doc_id}/visual-graph")
async def create_or_get_visual_graph(
    doc_id: str,
    body: ReportGenerateRequest = ReportGenerateRequest(),
    p: Principal = Depends(get_current_user),
):
    await verify_project_access(p, body.project_id)
    art = await get_document_artifact(doc_id, p.tenant)
    cached_vg = (art or {}).get("visual_graph")
    has_mindmap = isinstance(cached_vg, dict) and "id" in cached_vg and "children" in cached_vg
    if has_mindmap and not body.force_regenerate:
        return {"doc_id": doc_id, "visual_graph": cached_vg, "cached": True}

    existing_guide = (art or {}).get("study_guide")
    try:
        if not existing_guide:
            existing_guide = await generate_study_guide(doc_id, p.tenant, body.project_id)
            await update_document_report_field(doc_id, p.tenant, body.project_id, "study_guide", existing_guide)
        vg = await generate_visual_graph(doc_id, p.tenant, body.project_id, study_guide=existing_guide)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    await update_document_report_field(doc_id, p.tenant, body.project_id, "visual_graph", vg)
    return {"doc_id": doc_id, "visual_graph": vg, "cached": False}


@router.get("/{doc_id}")
async def get_cached_reports(
    doc_id: str,
    project_id: Optional[str] = None,
    p: Principal = Depends(get_current_user),
):
    proj = (project_id or p.project_id or "default").strip()
    await verify_project_access(p, proj)
    art = await get_document_artifact(doc_id, p.tenant)
    if not art:
        raise HTTPException(status_code=404, detail="Document reports not found.")
    return {
        "doc_id": doc_id,
        "title": art.get("title", ""),
        "summary": art.get("summary", ""),
        "study_guide": art.get("study_guide", ""),
        "visual_graph": art.get("visual_graph", {}),
    }
