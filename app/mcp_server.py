"""FastMCP Server for SAAR v3 — exposes Knowledge Search, Graph RAG, and Project tools.

Run natively:
    python -m app.mcp_server
"""
from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from app.auth import Principal
from app.mongo import get_document_artifact, list_projects as mongo_list_projects
from app.neo4j_db import query_graph_context
from app.rag import hybrid_retrieve_and_recover, refine_passages, rerank_passages

mcp = FastMCP("SAAR Enterprise AI v3")


@mcp.tool()
def search_knowledge(
    query: str,
    tenant_id: str = "demo-workspace",
    project_id: str = "default",
    subject: str = "mcp-agent",
) -> dict:
    """Search SAAR hybrid vector + BM25 knowledge base scoped by tenant and project."""
    p = Principal(
        subject=subject,
        tenant=tenant_id,
        groups=("workspace",),
        admin=False,
        email=subject,
        project_id=project_id,
    )
    candidates = hybrid_retrieve_and_recover(p, [query])
    ranked = rerank_passages(query, candidates)
    _, sources = refine_passages(ranked)
    return {"query": query, "tenant_id": tenant_id, "project_id": project_id, "sources": sources}


@mcp.tool()
async def query_knowledge_graph(
    query: str,
    tenant_id: str = "demo-workspace",
    project_id: str = "default",
    subject: str = "mcp-agent",
) -> dict:
    """Query Neo4j AuraDB Knowledge Graph triples scoped to tenant and project."""
    triples = await query_graph_context(tenant_id, project_id, query, ("workspace",), subject)
    return {"query": query, "triples": triples}


@mcp.tool()
async def list_projects(tenant_id: str = "demo-workspace") -> dict:
    """List workspace projects for a tenant."""
    projects = await mongo_list_projects(tenant_id)
    return {"tenant_id": tenant_id, "projects": projects}


@mcp.tool()
async def get_document_summary(document_id: str, tenant_id: str = "demo-workspace") -> dict:
    """Retrieve cached summary, study guide, and visual graph for an ingested document."""
    doc = await get_document_artifact(document_id, tenant_id)
    return doc or {"error": "Document artifact not found"}


if __name__ == "__main__":
    mcp.run()
