"""MongoDB Atlas (motor) persistence layer for SAAR v3.

Stores:
- projects: Workspace projects scoped by tenant_id
- documents: Document metadata & cached artifacts (summary, study_guide, visual_graph, status, file_type)
- chat_history: Multi-turn conversation history with extended `thinking` traces
- agent_sessions: Computer Agent session_id + pending_approval_id governance records

Falls back gracefully to an in-memory store if MONGODB_URI is not configured.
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
    from pymongo import ASCENDING, DESCENDING
except ImportError:  # pragma: no cover
    AsyncIOMotorClient = None  # type: ignore
    ASCENDING = 1
    DESCENDING = -1


_clients: Dict[int, Any] = {}

# In-memory fallback store when MONGODB_URI is empty
_MEM: Dict[str, List[Dict[str, Any]]] = {
    "projects": [],
    "documents": [],
    "chat_history": [],
    "agent_sessions": [],
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def mongo_enabled() -> bool:
    return bool(settings().mongodb_uri.strip()) and AsyncIOMotorClient is not None


def get_mongo_db():
    import asyncio
    uri = settings().mongodb_uri.strip()
    if not uri or AsyncIOMotorClient is None:
        return None
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    client = _clients.get(loop_id)
    if client is None:
        client = AsyncIOMotorClient(uri, serverSelectionTimeoutMS=5000)
        _clients[loop_id] = client
    return client[settings().mongodb_db_name]


async def ensure_indexes() -> bool:
    """Create MongoDB indexes for projects, documents, chat_history, and agent_sessions."""
    db = get_mongo_db()
    if db is None:
        return False
    await db.projects.create_index([("tenant_id", ASCENDING), ("project_id", ASCENDING)], unique=True)
    await db.documents.create_index([("tenant_id", ASCENDING), ("document_id", ASCENDING)], unique=True)
    await db.documents.create_index([("tenant_id", ASCENDING), ("project_id", ASCENDING), ("status", ASCENDING)])
    await db.chat_history.create_index([("tenant_id", ASCENDING), ("project_id", ASCENDING), ("conversation_id", ASCENDING), ("created_at", ASCENDING)])
    await db.agent_sessions.create_index([("tenant_id", ASCENDING), ("session_id", ASCENDING)], unique=True)
    await db.agent_sessions.create_index([("tenant_id", ASCENDING), ("project_id", ASCENDING), ("updated_at", DESCENDING)])
    return True


async def verify_mongo() -> dict:
    db = get_mongo_db()
    if db is None:
        return {"enabled": False, "connected": False, "mode": "in_memory_fallback"}
    await db.command("ping")
    return {"enabled": True, "connected": True, "database": settings().mongodb_db_name}


# --- Projects ---

async def list_projects(tenant_id: str, user_id: Optional[str] = None) -> List[Dict[str, Any]]:
    db = get_mongo_db()
    if db is None:
        items = [
            p for p in _MEM["projects"]
            if p["tenant_id"] == tenant_id and (not user_id or not p.get("user_id") or p["user_id"] == user_id or p["project_id"] == "default")
        ]
        if not any(p["project_id"] == "default" for p in items):
            default_proj = {
                "project_id": "default",
                "tenant_id": tenant_id,
                "user_id": user_id or "",
                "title": "Default Workspace",
                "name": "Default Workspace",
                "description": "Primary enterprise knowledge workspace",
                "created_at": _now_iso(),
            }
            _MEM["projects"].append(default_proj)
            items.insert(0, default_proj)
        for p in items:
            p["document_count"] = sum(
                1 for d in _MEM["documents"]
                if d["tenant_id"] == tenant_id and d["project_id"] == p["project_id"]
            )
        return items

    query: Dict[str, Any] = {"tenant_id": tenant_id}
    if user_id:
        query["$or"] = [{"user_id": user_id}, {"user_id": {"$exists": False}}, {"user_id": ""}, {"project_id": "default"}]
    cursor = db.projects.find(query, {"_id": 0}).sort("created_at", 1)
    items = await cursor.to_list(length=100)
    if not any(p.get("project_id") == "default" for p in items):
        default_proj = {
            "project_id": "default",
            "tenant_id": tenant_id,
            "user_id": user_id or "",
            "title": "Default Workspace",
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
    for p in items:
        p.setdefault("title", p.get("name", p["project_id"]))
        p["document_count"] = await db.documents.count_documents(
            {"tenant_id": tenant_id, "project_id": p["project_id"]}
        )
    return items


async def get_project(tenant_id: str, project_id: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if project_id == "default":
        return {"project_id": "default", "tenant_id": tenant_id, "title": "Default Workspace", "name": "Default Workspace"}
    db = get_mongo_db()
    if db is None:
        for p in _MEM["projects"]:
            if p["tenant_id"] == tenant_id and p["project_id"] == project_id:
                if not user_id or not p.get("user_id") or p["user_id"] == user_id:
                    return p
        return None
    query: Dict[str, Any] = {"tenant_id": tenant_id, "project_id": project_id}
    if user_id:
        query["$or"] = [{"user_id": user_id}, {"user_id": {"$exists": False}}, {"user_id": ""}]
    return await db.projects.find_one(query, {"_id": 0})


async def create_project(
    tenant_id: str,
    name: str,
    description: str = "",
    project_id: Optional[str] = None,
    user_id: str = "",
) -> Dict[str, Any]:
    pid = (project_id or "").strip() or f"proj-{uuid.uuid4().hex[:8]}"
    clean_title = name.strip()
    doc = {
        "project_id": pid,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "title": clean_title,
        "name": clean_title,
        "description": description.strip(),
        "created_at": _now_iso(),
    }
    db = get_mongo_db()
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


async def update_project(tenant_id: str, project_id: str, title: str, user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    clean = title.strip()
    db = get_mongo_db()
    if db is None:
        for p in _MEM["projects"]:
            if p["tenant_id"] == tenant_id and p["project_id"] == project_id:
                if not user_id or not p.get("user_id") or p["user_id"] == user_id:
                    p["title"] = clean
                    p["name"] = clean
                    return p
        return None
    query: Dict[str, Any] = {"tenant_id": tenant_id, "project_id": project_id}
    if user_id:
        query["$or"] = [{"user_id": user_id}, {"user_id": {"$exists": False}}, {"user_id": ""}]
    res = await db.projects.find_one_and_update(
        query,
        {"$set": {"title": clean, "name": clean}},
        projection={"_id": 0},
        return_document=True,
    )
    return res


async def delete_project(tenant_id: str, project_id: str, user_id: Optional[str] = None) -> bool:
    if project_id == "default":
        return False
    db = get_mongo_db()
    if db is None:
        before = len(_MEM["projects"])
        _MEM["projects"] = [
            p for p in _MEM["projects"]
            if not (p["tenant_id"] == tenant_id and p["project_id"] == project_id and (not user_id or not p.get("user_id") or p["user_id"] == user_id))
        ]
        _MEM["documents"] = [d for d in _MEM["documents"] if not (d["tenant_id"] == tenant_id and d["project_id"] == project_id)]
        _MEM["chat_history"] = [c for c in _MEM["chat_history"] if not (c["tenant_id"] == tenant_id and c["project_id"] == project_id)]
        _MEM["agent_sessions"] = [s for s in _MEM["agent_sessions"] if not (s["tenant_id"] == tenant_id and s["project_id"] == project_id)]
        return len(_MEM["projects"]) < before

    query: Dict[str, Any] = {"tenant_id": tenant_id, "project_id": project_id}
    if user_id:
        query["$or"] = [{"user_id": user_id}, {"user_id": {"$exists": False}}, {"user_id": ""}]
    res = await db.projects.delete_one(query)
    if res.deleted_count:
        await db.documents.delete_many({"tenant_id": tenant_id, "project_id": project_id})
        await db.chat_history.delete_many({"tenant_id": tenant_id, "project_id": project_id})
        await db.agent_sessions.delete_many({"tenant_id": tenant_id, "project_id": project_id})
        return True
    return False


# --- Document Artifacts & Status ---

async def register_document(
    document_id: str,
    tenant_id: str,
    project_id: str,
    user_id: str,
    title: str,
    file_type: str = "document",
    status: str = "pending",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    doc = {
        "document_id": document_id,
        "tenant_id": tenant_id,
        "project_id": project_id,
        "user_id": user_id,
        "title": title,
        "file_type": file_type,
        "status": status,
        "error_message": "",
        "summary": "",
        "study_guide": "",
        "visual_graph": {"nodes": [], "edges": []},
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        **(extra or {}),
    }
    db = get_mongo_db()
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


async def set_document_status(
    document_id: str,
    tenant_id: str,
    status: str,
    error_message: str = "",
) -> None:
    db = get_mongo_db()
    if db is None:
        for d in _MEM["documents"]:
            if d["document_id"] == document_id and d["tenant_id"] == tenant_id:
                d["status"] = status
                d["error_message"] = error_message
                d["updated_at"] = _now_iso()
        return
    await db.documents.update_one(
        {"document_id": document_id, "tenant_id": tenant_id},
        {"$set": {"status": status, "error_message": error_message, "updated_at": _now_iso()}},
    )


async def list_project_documents(tenant_id: str, project_id: str) -> List[Dict[str, Any]]:
    db = get_mongo_db()
    if db is None:
        rows = [
            d for d in _MEM["documents"]
            if d["tenant_id"] == tenant_id and (d["project_id"] == project_id or d["project_id"] == "default")
        ]
        return sorted(rows, key=lambda x: x.get("updated_at", ""), reverse=True)
    cursor = db.documents.find(
        {"tenant_id": tenant_id, "project_id": {"$in": [project_id, "default"]}},
        {"_id": 0},
    ).sort("updated_at", -1)
    return await cursor.to_list(length=100)


async def upsert_document_artifact(
    document_id: str,
    tenant_id: str,
    project_id: str,
    title: str,
    file_type: str = "document",
    status: str = "completed",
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
        "error_message": "",
        "summary": summary,
        "study_guide": study_guide,
        "visual_graph": visual_graph or {"nodes": [], "edges": []},
        "updated_at": _now_iso(),
    }
    db = get_mongo_db()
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
    db = get_mongo_db()
    if db is None:
        for d in _MEM["documents"]:
            if d["document_id"] == document_id and d["tenant_id"] == tenant_id:
                return d
        return None
    return await db.documents.find_one({"document_id": document_id, "tenant_id": tenant_id}, {"_id": 0})


async def update_document_report_field(
    document_id: str,
    tenant_id: str,
    project_id: str,
    field_name: str,
    value: Any,
) -> None:
    """Cache an individual report artifact (`summary`, `study_guide`, or `visual_graph`) in MongoDB."""
    db = get_mongo_db()
    if db is None:
        for d in _MEM["documents"]:
            if d["document_id"] == document_id and d["tenant_id"] == tenant_id:
                d[field_name] = value
                d["updated_at"] = _now_iso()
                return
        _MEM["documents"].append({
            "document_id": document_id,
            "tenant_id": tenant_id,
            "project_id": project_id,
            "title": document_id,
            "file_type": "document",
            "status": "completed",
            field_name: value,
            "updated_at": _now_iso(),
        })
        return

    await db.documents.update_one(
        {"document_id": document_id, "tenant_id": tenant_id},
        {
            "$set": {field_name: value, "updated_at": _now_iso()},
            "$setOnInsert": {
                "document_id": document_id,
                "tenant_id": tenant_id,
                "project_id": project_id,
                "title": document_id,
                "file_type": "document",
                "status": "completed",
            },
        },
        upsert=True,
    )


# --- Chat History ---

async def append_chat_message(
    tenant_id: str,
    project_id: str,
    conversation_id: str,
    role: str,
    content: str,
    thinking: str = "",
    sources: Optional[List[Dict[str, Any]]] = None,
    agent_used: str = "",
    reflection_mode: str = "none",
    message_id: Optional[str] = None,
) -> Dict[str, Any]:
    mid = message_id or str(uuid.uuid4())
    entry = {
        "message_id": mid,
        "tenant_id": tenant_id,
        "project_id": project_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "thinking": thinking,
        "sources": sources or [],
        "agent_used": agent_used,
        "reflection_mode": reflection_mode,
        "created_at": _now_iso(),
    }
    db = get_mongo_db()
    if db is None:
        _MEM["chat_history"].append(entry)
        return entry
    await db.chat_history.insert_one(dict(entry))
    return entry


async def get_chat_history(
    tenant_id: str,
    project_id: str,
    conversation_id: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    db = get_mongo_db()
    if db is None:
        rows = [
            m for m in _MEM["chat_history"]
            if m["tenant_id"] == tenant_id
            and m["project_id"] == project_id
            and (conversation_id is None or m["conversation_id"] == conversation_id)
        ]
        return rows[-limit:]
    query: Dict[str, Any] = {"tenant_id": tenant_id, "project_id": project_id}
    if conversation_id is not None:
        query["conversation_id"] = conversation_id
    cursor = db.chat_history.find(query, {"_id": 0}).sort("created_at", 1).limit(limit)
    return await cursor.to_list(length=limit)


# --- Agent Sessions ---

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
    db = get_mongo_db()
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
    db = get_mongo_db()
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
