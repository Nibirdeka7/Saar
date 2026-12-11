"""Backward-compatible re-export from app.db.mongo."""
from app.db.mongo import (
    append_chat_message,
    create_project,
    ensure_indexes,
    get_chat_history,
    get_document_artifact,
    list_agent_sessions,
    list_projects,
    mongo_enabled,
    save_agent_session,
    upsert_document_artifact,
    verify_mongo,
)

__all__ = [
    "append_chat_message",
    "create_project",
    "ensure_indexes",
    "get_chat_history",
    "get_document_artifact",
    "list_agent_sessions",
    "list_projects",
    "mongo_enabled",
    "save_agent_session",
    "upsert_document_artifact",
    "verify_mongo",
]
