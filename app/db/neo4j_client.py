"""Neo4j AuraDB Free singleton async driver and Knowledge Graph layer.

Provides tenant/project label formatting (`Tenant_{tenant_id}_Proj_{project_id}`),
health verification, and RBAC-scoped graph upsert/query helpers.
Falls back gracefully to an in-memory graph when NEO4J_URI is not configured.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from app.config import settings

log = logging.getLogger("prodRag.neo4j")

try:
    from neo4j import AsyncGraphDatabase
except ImportError:  # pragma: no cover
    AsyncGraphDatabase = None  # type: ignore

_drivers: Dict[int, Any] = {}
_MEM_GRAPH: Dict[Tuple[str, str], Dict[str, Any]] = {}


def format_tenant_project_label(tenant_id: str, project_id: str) -> str:
    """Format a safe Cypher label `Tenant_{tenant_id}_Proj_{project_id}`."""
    t_clean = re.sub(r"[^a-zA-Z0-9_]", "_", tenant_id.strip() or "default")
    p_clean = re.sub(r"[^a-zA-Z0-9_]", "_", project_id.strip() or "default")
    return f"Tenant_{t_clean}_Proj_{p_clean}"


def neo4j_enabled() -> bool:
    cfg = settings()
    return bool(cfg.neo4j_uri.strip() and cfg.neo4j_password.strip()) and AsyncGraphDatabase is not None


def get_driver():
    """Return per-event-loop async Neo4j driver."""
    import asyncio
    if not neo4j_enabled():
        return None
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    driver = _drivers.get(loop_id)
    if driver is None:
        cfg = settings()
        driver = AsyncGraphDatabase.driver(
            cfg.neo4j_uri.strip(),
            auth=(cfg.neo4j_username.strip() or "neo4j", cfg.neo4j_password.strip()),
        )
        _drivers[loop_id] = driver
    return driver


async def verify_neo4j() -> dict:
    driver = get_driver()
    if driver is None:
        return {"enabled": False, "connected": False, "mode": "in_memory_fallback"}
    await driver.verify_connectivity()
    return {"enabled": True, "connected": True, "uri": settings().neo4j_uri}


async def close_driver() -> None:
    import asyncio
    try:
        loop_id = id(asyncio.get_running_loop())
    except RuntimeError:
        loop_id = 0
    driver = _drivers.pop(loop_id, None)
    if driver is not None:
        await driver.close()


def _bucket(tenant_id: str, project_id: str) -> Dict[str, Any]:
    key = (tenant_id, project_id)
    if key not in _MEM_GRAPH:
        _MEM_GRAPH[key] = {"nodes": {}, "edges": []}
    return _MEM_GRAPH[key]


async def upsert_document_graph(
    tenant_id: str,
    project_id: str,
    document_id: str,
    owner_sub: str,
    allowed_groups: List[str],
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Persist extracted entities and relationships scoped to tenant_id + project_id."""
    driver = get_driver()
    if driver is None:
        b = _bucket(tenant_id, project_id)
        b["edges"] = [e for e in b["edges"] if e.get("document_id") != document_id]
        for n in nodes:
            nid = n["id"]
            b["nodes"][nid] = {
                **n,
                "tenant_id": tenant_id,
                "project_id": project_id,
                "document_id": document_id,
                "owner_sub": owner_sub,
                "allowed_groups": list(allowed_groups),
            }
        for e in edges:
            b["edges"].append({
                **e,
                "tenant_id": tenant_id,
                "project_id": project_id,
                "document_id": document_id,
                "owner_sub": owner_sub,
                "allowed_groups": list(allowed_groups),
            })
        return {"nodes": nodes, "edges": edges}

    scope_label = format_tenant_project_label(tenant_id, project_id)
    async with driver.session() as session:
        await session.run(
            f"MATCH (n:`{scope_label}` {{document_id: $document_id}}) DETACH DELETE n",
            document_id=document_id,
        )
        for n in nodes:
            await session.run(
                f"""
                MERGE (e:Entity:`{scope_label}` {{id: $id, tenant_id: $tenant_id, project_id: $project_id}})
                SET e.label = $label,
                    e.type = $type,
                    e.document_id = $document_id,
                    e.owner_sub = $owner_sub,
                    e.allowed_groups = $allowed_groups
                """,
                id=n["id"],
                label=n.get("label", n["id"]),
                type=n.get("type", "Concept"),
                tenant_id=tenant_id,
                project_id=project_id,
                document_id=document_id,
                owner_sub=owner_sub,
                allowed_groups=list(allowed_groups),
            )
        for e in edges:
            await session.run(
                f"""
                MATCH (a:`{scope_label}` {{id: $source, tenant_id: $tenant_id, project_id: $project_id}})
                MATCH (b:`{scope_label}` {{id: $target, tenant_id: $tenant_id, project_id: $project_id}})
                MERGE (a)-[r:RELATES {{label: $label, document_id: $document_id}}]->(b)
                SET r.tenant_id = $tenant_id,
                    r.project_id = $project_id,
                    r.owner_sub = $owner_sub,
                    r.allowed_groups = $allowed_groups
                """,
                source=e["source"],
                target=e["target"],
                label=e.get("label", "RELATED_TO"),
                tenant_id=tenant_id,
                project_id=project_id,
                document_id=document_id,
                owner_sub=owner_sub,
                allowed_groups=list(allowed_groups),
            )
    return {"nodes": nodes, "edges": edges}


async def query_graph_context(
    tenant_id: str,
    project_id: str,
    query: str,
    groups: Tuple[str, ...],
    owner_sub: str,
    limit: int = 10,
) -> List[str]:
    """Retrieve RBAC-filtered graph triples matching query terms."""
    terms = [t.lower() for t in re.findall(r"[a-z0-9_-]{3,}", query)]
    if not terms:
        return []

    driver = get_driver()
    if driver is None:
        b = _bucket(tenant_id, project_id)
        triples: List[str] = []
        allowed_set = set(groups)
        for e in b["edges"]:
            if e.get("owner_sub") != owner_sub and not (set(e.get("allowed_groups", [])) & allowed_set):
                continue
            src = b["nodes"].get(e["source"], {}).get("label", e["source"])
            tgt = b["nodes"].get(e["target"], {}).get("label", e["target"])
            rel = e.get("label", "RELATED_TO")
            text = f"{src} --[{rel}]--> {tgt}"
            if any(t in text.lower() for t in terms):
                triples.append(text)
                if len(triples) >= limit:
                    break
        return triples

    scope_label = format_tenant_project_label(tenant_id, project_id)
    async with driver.session() as session:
        res = await session.run(
            f"""
            MATCH (a:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
                  -[r:RELATES]->
                  (b:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
            WHERE (a.owner_sub = $owner_sub OR any(g IN a.allowed_groups WHERE g IN $groups))
              AND any(t IN $terms WHERE toLower(a.label) CONTAINS t OR toLower(b.label) CONTAINS t OR toLower(r.label) CONTAINS t)
            RETURN a.label AS src, r.label AS rel, b.label AS tgt
            LIMIT $limit
            """,
            tenant_id=tenant_id,
            project_id=project_id,
            owner_sub=owner_sub,
            groups=list(groups),
            terms=terms,
            limit=limit,
        )
        records = [record async for record in res]
        return [f"{r['src']} --[{r['rel']}]--> {r['tgt']}" for r in records]


async def get_project_visual_graph(
    tenant_id: str,
    project_id: str,
    groups: Tuple[str, ...],
    owner_sub: str,
    document_id: Optional[str] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return React Flow compatible nodes & edges for the Knowledge Graph Explorer."""
    driver = get_driver()
    if driver is None:
        b = _bucket(tenant_id, project_id)
        allowed_set = set(groups)
        nodes = [
            {"id": n["id"], "label": n.get("label", n["id"]), "type": n.get("type", "Concept"), "document_id": n.get("document_id", "")}
            for n in b["nodes"].values()
            if (n.get("owner_sub") == owner_sub or bool(set(n.get("allowed_groups", [])) & allowed_set))
            and (document_id is None or n.get("document_id") == document_id)
        ]
        node_ids = {n["id"] for n in nodes}
        edges = [
            {"id": f"{e['source']}->{e['target']}:{i}", "source": e["source"], "target": e["target"], "label": e.get("label", "RELATED_TO")}
            for i, e in enumerate(b["edges"])
            if e["source"] in node_ids and e["target"] in node_ids
            and (document_id is None or e.get("document_id") == document_id)
        ]
        return {"nodes": nodes, "edges": edges}

    scope_label = format_tenant_project_label(tenant_id, project_id)
    async with driver.session() as session:
        doc_filter = "AND a.document_id = $document_id" if document_id else ""
        res = await session.run(
            f"""
            MATCH (a:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
            WHERE (a.owner_sub = $owner_sub OR any(g IN a.allowed_groups WHERE g IN $groups))
            {doc_filter}
            OPTIONAL MATCH (a)-[r:RELATES]->(b:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
            RETURN a.id AS a_id, a.label AS a_label, a.type AS a_type, a.document_id AS a_doc,
                   r.label AS r_label, b.id AS b_id, b.label AS b_label, b.type AS b_type, b.document_id AS b_doc
            LIMIT 250
            """,
            tenant_id=tenant_id,
            project_id=project_id,
            owner_sub=owner_sub,
            groups=list(groups),
            document_id=document_id,
        )
        nodes_map: Dict[str, Dict[str, Any]] = {}
        edges: List[Dict[str, Any]] = []
        idx = 0
        async for rec in res:
            if rec["a_id"]:
                nodes_map[rec["a_id"]] = {
                    "id": rec["a_id"],
                    "label": rec["a_label"] or rec["a_id"],
                    "type": rec["a_type"] or "Concept",
                    "document_id": rec["a_doc"] or "",
                }
            if rec["b_id"]:
                nodes_map[rec["b_id"]] = {
                    "id": rec["b_id"],
                    "label": rec["b_label"] or rec["b_id"],
                    "type": rec["b_type"] or "Concept",
                    "document_id": rec["b_doc"] or "",
                }
                if rec["r_label"]:
                    idx += 1
                    edges.append({
                        "id": f"{rec['a_id']}->{rec['b_id']}:{idx}",
                        "source": rec["a_id"],
                        "target": rec["b_id"],
                        "label": rec["r_label"],
                    })
        return {"nodes": list(nodes_map.values()), "edges": edges}
