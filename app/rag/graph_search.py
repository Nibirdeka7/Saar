"""Neo4j Knowledge Graph Search Tool for SAAR v3."""
from __future__ import annotations

import logging
import re
from typing import List

from app.db.neo4j_client import format_tenant_project_label, get_driver, query_graph_context

log = logging.getLogger("prodRag.graph_search")


async def search_knowledge_graph(
    search_keywords: List[str],
    tenant_id: str,
    user_id: str,
    project_id: str,
    limit: int = 15,
) -> List[str]:
    """Execute parameterized multi-hop Cypher MATCH / OPTIONAL MATCH scoped to (tenant_id, project_id).

    Matches node `id` case-insensitively against `search_keywords` and formats clean triples:
    `Entity A -[RELATIONSHIP]-> Entity B`.
    """
    keywords = [k.strip().lower() for k in search_keywords if k and k.strip()]
    if not keywords:
        return []

    driver = get_driver()
    if driver is None:
        return await query_graph_context(
            tenant_id=tenant_id,
            project_id=project_id,
            query=" ".join(keywords),
            groups=("workspace",),
            owner_sub=user_id,
            limit=limit,
        )

    scope_label = format_tenant_project_label(tenant_id, project_id)
    cypher = f"""
    MATCH (a:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
    WHERE any(kw IN $keywords WHERE toLower(a.id) CONTAINS kw OR toLower(coalesce(a.label, '')) CONTAINS kw)
    OPTIONAL MATCH (a)-[r1:RELATES]->(b:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
    OPTIONAL MATCH (b)-[r2:RELATES]->(c:`{scope_label}` {{tenant_id: $tenant_id, project_id: $project_id}})
    RETURN a.id AS a_id, type(r1) AS r1_type, r1.label AS r1_label, b.id AS b_id,
           r2.label AS r2_label, c.id AS c_id
    LIMIT $limit
    """
    facts: List[str] = []
    seen = set()
    try:
        async with driver.session() as session:
            res = await session.run(
                cypher,
                tenant_id=tenant_id,
                project_id=project_id,
                keywords=keywords,
                limit=limit,
            )
            async for rec in res:
                if rec["a_id"] and rec["b_id"]:
                    rel1 = rec["r1_label"] or rec["r1_type"] or "RELATED_TO"
                    f1 = f"{rec['a_id']} -[{rel1}]-> {rec['b_id']}"
                    if f1 not in seen:
                        seen.add(f1)
                        facts.append(f1)
                if rec["b_id"] and rec["c_id"]:
                    rel2 = rec["r2_label"] or "RELATED_TO"
                    f2 = f"{rec['b_id']} -[{rel2}]-> {rec['c_id']}"
                    if f2 not in seen:
                        seen.add(f2)
                        facts.append(f2)
    except Exception as exc:
        log.warning("Neo4j graph search failed (%s); returning empty facts.", exc)
    return facts
