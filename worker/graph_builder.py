"""Knowledge Graph Extraction & Neo4j AuraDB Upsert Pipeline for SAAR v3."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.bedrock import get_complex_llm
from app.db.neo4j_client import (
    format_tenant_project_label,
    get_driver,
    upsert_document_graph,
)

log = logging.getLogger("prodRag.graph_builder")


class GraphNode(BaseModel):
    id: str = Field(description="Canonical short entity identifier or name")
    type: str = Field(default="Concept", description="Entity category: Policy, System, Role, Metric, Concept")


class GraphRelationship(BaseModel):
    source: str = Field(description="Source node id")
    target: str = Field(description="Target node id")
    type: str = Field(default="RELATED_TO", description="Relationship verb in UPPER_SNAKE_CASE")


class GraphExtractionSchema(BaseModel):
    nodes: List[GraphNode] = Field(default_factory=list)
    relationships: List[GraphRelationship] = Field(default_factory=list)


def _split_medium_chunks(text: str, chunk_size: int = 2500, overlap: int = 200) -> List[str]:
    if not text:
        return []
    chunks = []
    pos = 0
    while pos < len(text):
        chunks.append(text[pos : pos + chunk_size])
        if pos + chunk_size >= len(text):
            break
        pos += chunk_size - overlap
    return chunks


def extract_graph_from_text(text: str, title: str = "Document") -> GraphExtractionSchema:
    """Split text into ~2,500-char chunks and extract entities/relationships via get_complex_llm()."""
    medium_chunks = _split_medium_chunks(text, chunk_size=2500, overlap=200)[:6]
    nodes_map: Dict[str, GraphNode] = {}
    rels: List[GraphRelationship] = []

    try:
        extractor = get_complex_llm().with_structured_output(GraphExtractionSchema)
        for chunk in medium_chunks:
            prompt = (
                f"Extract key enterprise entities and directional relationships from '{title}'. "
                "Keep entity IDs concise and canonical.\n\n"
                f"Text:\n{chunk}"
            )
            res = extractor.invoke(prompt)
            if isinstance(res, GraphExtractionSchema):
                for n in res.nodes:
                    if n.id.strip():
                        nodes_map[n.id.strip()] = GraphNode(id=n.id.strip(), type=n.type.strip() or "Concept")
                for r in res.relationships:
                    if r.source.strip() and r.target.strip():
                        rels.append(
                            GraphRelationship(
                                source=r.source.strip(),
                                target=r.target.strip(),
                                type=re.sub(r"[^A-Z0-9_]", "_", r.type.strip().upper()) or "RELATED_TO",
                            )
                        )
    except Exception as exc:
        log.debug("LLM graph extraction unavailable (%s); using deterministic fallback.", exc)

    if not nodes_map:
        doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", title)[:32] or "Document"
        nodes_map[doc_id] = GraphNode(id=doc_id, type="Document")
        for code in list(dict.fromkeys(re.findall(r"\b[A-Z]{2,6}-\d{2,5}\b", text)))[:10]:
            nodes_map[code] = GraphNode(id=code, type="Policy")
            rels.append(GraphRelationship(source=doc_id, target=code, type="DEFINES"))

    valid_ids = set(nodes_map.keys())
    valid_rels = [r for r in rels if r.source in valid_ids and r.target in valid_ids]
    return GraphExtractionSchema(nodes=list(nodes_map.values()), relationships=valid_rels)


def build_cypher_merge_queries(
    tenant_id: str,
    user_id: str,
    project_id: str,
    doc_id: str,
    nodes: List[GraphNode | Dict[str, Any]],
    relationships: List[GraphRelationship | Dict[str, Any]],
) -> Tuple[str, List[Tuple[str, Dict[str, Any]]], List[Tuple[str, Dict[str, Any]]]]:
    """Build parameterized Cypher MERGE queries tagged with tenant_id, user_id, project_id."""
    label = format_tenant_project_label(tenant_id, project_id)
    node_queries: List[Tuple[str, Dict[str, Any]]] = []
    rel_queries: List[Tuple[str, Dict[str, Any]]] = []

    for n in nodes:
        nid = n.id if isinstance(n, GraphNode) else str(n["id"])
        ntype = n.type if isinstance(n, GraphNode) else str(n.get("type", "Concept"))
        cypher = (
            f"MERGE (e:Entity:`{label}` {{id: $id, tenant_id: $tenant_id, project_id: $project_id}}) "
            "SET e.label = $label, e.type = $type, e.user_id = $user_id, e.document_id = $document_id"
        )
        node_queries.append((
            cypher,
            {
                "id": nid,
                "label": nid,
                "type": ntype,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "project_id": project_id,
                "document_id": doc_id,
            },
        ))

    for r in relationships:
        src = r.source if isinstance(r, GraphRelationship) else str(r["source"])
        tgt = r.target if isinstance(r, GraphRelationship) else str(r["target"])
        rtype = r.type if isinstance(r, GraphRelationship) else str(r.get("type", "RELATED_TO"))
        cypher = (
            f"MATCH (a:`{label}` {{id: $source, tenant_id: $tenant_id, project_id: $project_id}}) "
            f"MATCH (b:`{label}` {{id: $target, tenant_id: $tenant_id, project_id: $project_id}}) "
            "MERGE (a)-[rel:RELATES {type: $rel_type, document_id: $document_id}]->(b) "
            "SET rel.label = $rel_type, rel.tenant_id = $tenant_id, rel.user_id = $user_id, rel.project_id = $project_id"
        )
        rel_queries.append((
            cypher,
            {
                "source": src,
                "target": tgt,
                "rel_type": rtype,
                "tenant_id": tenant_id,
                "user_id": user_id,
                "project_id": project_id,
                "document_id": doc_id,
            },
        ))

    return label, node_queries, rel_queries


async def upsert_knowledge_graph(
    tenant_id: str,
    user_id: str,
    project_id: str,
    doc_id: str,
    schema: GraphExtractionSchema,
    allowed_groups: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Persist GraphExtractionSchema to Neo4j AuraDB (or in-memory fallback if NEO4J_URI unset)."""
    groups = list(allowed_groups or ["workspace"])
    node_dicts = [{"id": n.id, "label": n.id, "type": n.type} for n in schema.nodes]
    edge_dicts = [{"source": r.source, "target": r.target, "label": r.type} for r in schema.relationships]

    driver = get_driver()
    if driver is None:
        return await upsert_document_graph(
            tenant_id=tenant_id,
            project_id=project_id,
            document_id=doc_id,
            owner_sub=user_id,
            allowed_groups=groups,
            nodes=node_dicts,
            edges=edge_dicts,
        )

    label, node_queries, rel_queries = build_cypher_merge_queries(
        tenant_id=tenant_id,
        user_id=user_id,
        project_id=project_id,
        doc_id=doc_id,
        nodes=schema.nodes,
        relationships=schema.relationships,
    )
    async with driver.session() as session:
        await session.run(
            f"MATCH (n:`{label}` {{document_id: $document_id}}) DETACH DELETE n",
            document_id=doc_id,
        )
        for cypher, params in node_queries:
            await session.run(cypher, **params)
        for cypher, params in rel_queries:
            await session.run(cypher, **params)

    return {"nodes": node_dicts, "edges": edge_dicts}
