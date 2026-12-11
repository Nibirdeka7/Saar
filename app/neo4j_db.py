"""Backward-compatible re-export from app.db.neo4j_client."""
from app.db.neo4j_client import (
    close_driver,
    format_tenant_project_label,
    get_driver,
    get_project_visual_graph,
    neo4j_enabled,
    query_graph_context,
    upsert_document_graph,
    verify_neo4j,
)

__all__ = [
    "close_driver",
    "format_tenant_project_label",
    "get_driver",
    "get_project_visual_graph",
    "neo4j_enabled",
    "query_graph_context",
    "upsert_document_graph",
    "verify_neo4j",
]
