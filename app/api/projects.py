"""Multi-tenant Projects CRUD API router scoped by (tenant_id, user_id)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from app.auth import Principal, get_current_user
from app.db.mongo import (
    create_project as mongo_create_project,
    delete_project as mongo_delete_project,
    get_project as mongo_get_project,
    list_projects as mongo_list_projects,
    update_project as mongo_update_project,
)
from app.db.neo4j_client import format_tenant_project_label, get_driver
from app.db.postgres import audit, connection

router = APIRouter(prefix="/api/projects", tags=["projects"])


class ProjectCreateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str = Field(default="", max_length=300)


class ProjectUpdateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=120)


async def verify_project_access(principal: Principal, project_id: str) -> dict:
    """Verify the current user owns or has access to `project_id` within their tenant."""
    pid = (project_id or "default").strip() or "default"
    proj = await mongo_get_project(principal.tenant, pid, user_id=principal.user_id or principal.subject)
    if not proj:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Project '{pid}' not found or access denied.",
        )
    return proj


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_project_endpoint(
    body: ProjectCreateRequest,
    p: Principal = Depends(get_current_user),
):
    project_title = (body.title or body.name or "").strip()
    if not project_title:
        raise HTTPException(status_code=400, detail="Project title is required.")
    proj = await mongo_create_project(
        tenant_id=p.tenant,
        name=project_title,
        description=body.description,
        user_id=p.user_id or p.subject,
    )
    with connection() as conn:
        audit(
            conn,
            p.subject,
            p.tenant,
            "project_created",
            {"project_id": proj["project_id"], "title": proj["title"]},
            project_id=proj["project_id"],
        )
    return {"project": proj}


@router.get("")
async def list_projects_endpoint(p: Principal = Depends(get_current_user)):
    items = await mongo_list_projects(p.tenant, user_id=p.user_id or p.subject)
    return {"projects": items}


@router.patch("/{project_id}")
async def update_project_endpoint(
    project_id: str,
    body: ProjectUpdateRequest,
    p: Principal = Depends(get_current_user),
):
    updated = await mongo_update_project(
        tenant_id=p.tenant,
        project_id=project_id,
        title=body.title,
        user_id=p.user_id or p.subject,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Project not found or access denied.")
    return {"project": updated}


@router.delete("/{project_id}")
async def delete_project_endpoint(
    project_id: str,
    p: Principal = Depends(get_current_user),
):
    if project_id == "default":
        raise HTTPException(status_code=400, detail="Default workspace cannot be deleted.")

    deleted = await mongo_delete_project(
        tenant_id=p.tenant,
        project_id=project_id,
        user_id=p.user_id or p.subject,
    )
    if not deleted:
        raise HTTPException(status_code=404, detail="Project not found or access denied.")

    # Cascade cleanup in Neon Postgres
    with connection() as conn:
        conn.execute(
            "DELETE FROM child_chunks WHERE tenant_id = %s AND project_id = %s",
            (p.tenant, project_id),
        )
        conn.execute(
            "DELETE FROM parent_chunks WHERE tenant_id = %s AND project_id = %s",
            (p.tenant, project_id),
        )
        conn.execute(
            "DELETE FROM documents WHERE tenant_id = %s AND project_id = %s",
            (p.tenant, project_id),
        )
        audit(conn, p.subject, p.tenant, "project_deleted", {"project_id": project_id}, project_id=project_id)

    # Cascade cleanup in Neo4j AuraDB if enabled
    driver = get_driver()
    if driver is not None:
        try:
            label = format_tenant_project_label(p.tenant, project_id)
            async with driver.session() as session:
                await session.run(f"MATCH (n:`{label}`) DETACH DELETE n")
        except Exception as exc:
            import logging
            logging.getLogger("prodRag.projects").warning("Neo4j cascade cleanup skipped: %s", exc)

    return {"deleted": True, "project_id": project_id}
