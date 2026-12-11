"""MongoDB Atlas (motor) persistence layer for SAAR v3.

Stores:
- projects: Workspace projects scoped by tenant_id
- documents: Document metadata & cached artifacts (summary, study_guide, visual_graph, status, file_type)
- chat_history: Multi-turn conversation history with extended `thinking` traces
- agent_sessions: Computer Agent session_id + pending_approval_id governance records

Falls back gracefully to an in-memory store if MONGODB_URI is not configured,
ensuring zero-config local execution and offline unit testing.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from app.config import settings

log = logging.getLogger("prodRag.mongo")

try:
    from motor.motor_asyncio import AsyncIOMotorClient
except ImportError:  # pragma: no cover
    AsyncIOMotorClient = None  # type: ignore


_client: Any = None

# In-memory fallback store when MONGODB_URI is empty
_MEM: Dict[str, List[Dict[str, Any]]] = {
    "projects": [],
    "documents": [],
    "chat_history": [],
    "agent_sessions": [],
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _get_db():
    global _client
    uri = settings().mongodb_uri.strip()
    if not uri or AsyncIOMotorClient is None:
        return None
    if _client is None:
        _client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=5000)
    return _client[settings().mongodb_db]


def mongo_enabled() -> bool:
    return bool(settings().mongodb_uri.strip()) and AsyncIOMotorClient is not None


# --- Projects ---

async def list_projects(tenant_id: str) -> List[Dict[str, Any]]:
    db = _get_db()
    if db is None:
        items = [p for p in _MEM["projects"] if p["tenant_id"] == tenant_id]
        if not any(p["project_id"] == "default" for p in items):
            default_proj = {
                "project_id": "default",
                "tenant_id": tenant_id,
                "name": "Default Workspace",
                "description": "Primary enterprise knowledge workspace",
                "created_at": _now_iso(),
            }
            _MEM["projects"].append(default_proj)
            items.insert(0, default_proj)
        return items

    cursor = db.projects.find({"tenant_id": tenant_id}, {"_id": 0}).sort("created_at", 1)
    items = await cursor.to_list(length=100)
    if not any(p.get("project_id") == "default" for p in items):
        default_proj = {
            "project_id": "default",
            "tenant_id": tenant_id,
            "name": "Default Workspace",
            "description": "Primary enterprise knowledge workspace",
            "created_at": _now_iso(),
        }
        await db.projects.update_one(
            {"tenant_id": tenant_id, "project_id": "default"},
            {"$setOnInsert": default_proj},
            upsert=True,
        )
        items.insert(0, default_proj)
    return items


async def create_project(
    tenant_id: str,
    name: str,
    description: str = "",
    project_id: Optional[str] = None,
) -> Dict[str, Any]:
    pid = (project_id or "").strip() or f"proj-{uuid.uuid4().hex[:8]}"
    doc = {
        "project_id": pid,
        "tenant_id": tenant_id,
        "name": name.strip(),
        "description": description.strip(),
        "created_at": _now_iso(),
    }
    db = _get_db()
    if db is None:
        _MEM["projects"] = [p for p in _MEM["projects"] if not (p["tenant_id"] == tenant_id and p["project_id"] == pid)]
        _MEM["projects"].append(doc)
        return doc

    await db.projects.update_one(
        {"tenant_id": tenant_id, "project_id": pid},
        {"$set": doc},
        upsert=True,
    )
    return doc


# --- Document Artifacts (summary, study_guide, visual_graph, status, file_type) ---

async def upsert_document_artifact(
    document_id: str,
    tenant_id: str,
    project_id: str,
    title: str,
    file_type: str = "document",
    status: str = "ready",
    summary: str = "",
    study_guide: str = "",
    visual_graph: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    doc = {
        "document_id": document_id,
        "tenant_id": tenant_id,
        "project_id": project_id,
        "title": title,
        "file_type": file_type,
        "status": status,
        "summary": summary,
        "study_guide": study_guide,
        "visual_graph": visual_graph or {"nodes": [], "edges": []},
        "updated_at": _now_iso(),
    }
    db = _get_db()
    if db is None:
        _MEM["documents"] = [
            d for d in _MEM["documents"]
            if not (d["document_id"] == document_id and d["tenant_id"] == tenant_id)
        ]
        _MEM["documents"].append(doc)
        return doc

    await db.documents.update_one(
        {"document_id": document_id, "tenant_id": tenant_id},
        {"$set": doc},
        upsert=True,
    )
    return doc


async def get_document_artifact(document_id: str, tenant_id: str) -> Optional[Dict[str, Any]]:
    db = _get_db()
    if db is None:
        for d in _MEM["documents"]:
            if d["document_id"] == document_id and d["tenant_id"] == tenant_id:
                return d
        return None
    return await db.documents.find_one({"document_id": document_id, "tenant_id": tenant_id}, {"_id": 0})


# --- Chat History (with extended thinking) ---

async def append_chat_message(
    tenant_id: str,
    project_id: str,
    conversation_id: str,
    role: str,
    content: str,
    thinking: str = "",
    sources: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    entry = {
        "tenant_id": tenant_id,
        "project_id": project_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "thinking": thinking,
        "sources": sources or [],
        "created_at": _now_iso(),
    }
    db = _get_db()
    if db is None:
        _MEM["chat_history"].append(entry)
        return entry
    await db.chat_history.insert_one(dict(entry))
    return entry


async def get_chat_history(
    tenant_id: str,
    project_id: str,
    conversation_id: str,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    db = _get_db()
    if db is None:
        rows = [
            m for m in _MEM["chat_history"]
            if m["tenant_id"] == tenant_id
            and m["project_id"] == project_id
            and m["conversation_id"] == conversation_id
        ]
        return rows[-limit:]
    cursor = db.chat_history.find(
        {"tenant_id": tenant_id, "project_id": project_id, "conversation_id": conversation_id},
        {"_id": 0},
    ).sort("created_at", 1).limit(limit)
    return await cursor.to_list(length=limit)


# --- Agent Sessions (Computer Agent + HITL pending_approval_id) ---

async def save_agent_session(
    session_id: str,
    tenant_id: str,
    project_id: str,
    actor: str,
    goal: str,
    status: str = "active",
    pending_approval_id: Optional[str] = None,
    steps: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    record = {
        "session_id": session_id,
        "tenant_id": tenant_id,
        "project_id": project_id,
        "actor": actor,
        "goal": goal,
        "status": status,
        "pending_approval_id": pending_approval_id,
        "steps": steps or [],
        "updated_at": _now_iso(),
    }
    db = _get_db()
    if db is None:
        _MEM["agent_sessions"] = [
            s for s in _MEM["agent_sessions"]
            if not (s["session_id"] == session_id and s["tenant_id"] == tenant_id)
        ]
        _MEM["agent_sessions"].append(record)
        return record
    await db.agent_sessions.update_one(
        {"session_id": session_id, "tenant_id": tenant_id},
        {"$set": record},
        upsert=True,
    )
    return record


async def list_agent_sessions(tenant_id: str, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
    db = _get_db()
    if db is None:
        return [
            s for s in _MEM["agent_sessions"]
            if s["tenant_id"] == tenant_id and (project_id is None or s["project_id"] == project_id)
        ]
    query: Dict[str, Any] = {"tenant_id": tenant_id}
    if project_id:
        query["project_id"] = project_id
    cursor = db.agent_sessions.find(query, {"_id": 0}).sort("updated_at", -1).limit(50)
    return await cursor.to_list(length=50)
