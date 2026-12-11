"""Hybrid Dense (Neon pgvector) + Image Summary + Sparse (Okapi BM25) + RRF Retrieval."""
from __future__ import annotations

import asyncio
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from app.aws import answer as bedrock_chat, embed
from app.config import settings
from app.db.postgres import connection

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "i", "in", "is", "it", "its", "of",
    "on", "or", "that", "the", "their", "this", "to", "was", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
}


def tokenize(text: str) -> List[str]:
    return [
        w for w in re.findall(r"[a-z0-9_-]+", text.lower())
        if len(w) > 1 and w not in STOP_WORDS
    ]


def rewrite_queries(question: str, history: List[Dict[str, Any]]) -> List[str]:
    cfg = settings()
    recent = history[-(cfg.memory_turns * 2) :]
    hist_str = "\n".join(f"{m['role'].capitalize()}: {m['content'][:250]}" for m in recent)
    prompt = (
        "Rewrite the user's question into 2 standalone search queries for an enterprise document search engine. "
        "Resolve any pronouns ('it', 'that', 'they', 'this') using the conversation history. "
        "Include exact policy IDs, numbers, or domain synonyms if relevant. "
        "Return ONLY the rewritten queries, one per line, without numbering or bullets.\n\n"
        f"Conversation history:\n{hist_str or '(none)'}\n\nUser question: {question}"
    )
    variants = [question]
    try:
        raw = bedrock_chat(prompt, "", [])
        for line in raw.splitlines():
            cleaned = line.strip(" -*0123456789.").strip()
            if cleaned and cleaned.lower() != question.lower():
                variants.append(cleaned)
    except Exception:
        pass
    return variants[:3]


def _pgvector_query(
    tenant_id: str,
    project_id: str,
    query_vec: List[float],
    groups: Tuple[str, ...],
    owner_sub: str,
    chunk_types: Tuple[str, ...],
    top_k: int,
) -> List[Dict[str, Any]]:
    if not query_vec:
        return []
    vec_literal = "[" + ",".join(f"{x:.8f}" for x in query_vec) + "]"
    try:
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT id, parent_chunk_id, document_id, chunk_type, content, image_url, metadata,
                       1 - (embedding <=> %s::vector) AS score
                FROM child_chunks
                WHERE tenant_id = %s
                  AND (project_id = %s OR project_id = 'default')
                  AND (user_id = %s OR acl_groups && %s::text[])
                  AND chunk_type = ANY(%s)
                  AND embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vec_literal, tenant_id, project_id, owner_sub, list(groups), list(chunk_types), vec_literal, top_k),
            ).fetchall()
    except Exception:
        return []

    results = []
    for r in rows:
        meta = r.get("metadata") or {}
        results.append({
            "id": r["id"],
            "score": float(r["score"] or 0.0),
            "metadata": {
                "parent_id": r["parent_chunk_id"],
                "document_id": r["document_id"],
                "title": meta.get("title", "Document"),
                "page": meta.get("page_number", 1),
                "section": meta.get("section", ""),
                "chunk_type": r.get("chunk_type", "child"),
                "image_url": r.get("image_url", ""),
                "text": r["content"],
            },
        })
    return results


def pgvector_search_db(
    tenant_id: str,
    project_id: str,
    query_vec: List[float],
    groups: Tuple[str, ...],
    owner_sub: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    return _pgvector_query(tenant_id, project_id, query_vec, groups, owner_sub, ("child", "pdf_table"), top_k)


def pgvector_image_search(
    tenant_id: str,
    project_id: str,
    query_vec: List[float],
    groups: Tuple[str, ...],
    owner_sub: str,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    return _pgvector_query(tenant_id, project_id, query_vec, groups, owner_sub, ("image_summary",), top_k)


def bm25_search_db(
    tenant_id: str,
    query: str,
    top_k: int,
    project_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Pure-Python Okapi BM25 over Neon parent_chunks scoped by (tenant_id, project_id)."""
    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    with connection() as conn:
        if project_id and project_id != "default":
            rows = conn.execute(
                "SELECT parent_id, document_id, title, page_number, section, content "
                "FROM parent_chunks WHERE tenant_id = %s AND (project_id = %s OR project_id = 'default')",
                (tenant_id, project_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT parent_id, document_id, title, page_number, section, content "
                "FROM parent_chunks WHERE tenant_id = %s",
                (tenant_id,),
            ).fetchall()

    if not rows:
        return []

    parsed_rows = []
    for r in rows:
        if isinstance(r, dict):
            parsed_rows.append((
                r["parent_id"], r["document_id"], r["title"],
                r["page_number"], r["section"], r["content"],
            ))
        else:
            parsed_rows.append(tuple(r))

    docs_tokens = [tokenize(r[5]) for r in parsed_rows]
    avg_dl = sum(len(t) for t in docs_tokens) / max(len(docs_tokens), 1)
    n_docs = len(parsed_rows)

    df = Counter()
    for tokens in docs_tokens:
        for t in set(tokens):
            df[t] += 1

    k1, b = 1.5, 0.75
    scored = []
    for row, d_tokens in zip(parsed_rows, docs_tokens):
        tf = Counter(d_tokens)
        dl = len(d_tokens)
        score = 0.0
        for qt in q_tokens:
            if qt not in tf:
                continue
            idf = math.log((n_docs - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            num = tf[qt] * (k1 + 1.0)
            den = tf[qt] + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * (num / den)
        if score > 0:
            scored.append((score, row))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [
        {
            "id": r[0],
            "score": score,
            "metadata": {
                "parent_id": r[0],
                "document_id": r[1],
                "title": r[2],
                "page": r[3],
                "section": r[4],
                "chunk_type": "parent",
                "text": r[5],
            },
        }
        for score, r in scored[:top_k]
    ]


def rrf_fuse(ranked_lists: List[List[Dict[str, Any]]], k: int = 60) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Merge ranked candidate lists via Reciprocal Rank Fusion (RRF, k=60)."""
    rrf_scores: Dict[str, float] = {}
    hit_map: Dict[str, Dict[str, Any]] = {}
    for hits in ranked_lists:
        for rank, h in enumerate(hits):
            pid = (h.get("metadata") or {}).get("parent_id") or h["id"]
            rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (k + rank)
            if pid not in hit_map:
                hit_map[pid] = h
    return rrf_scores, hit_map


async def hybrid_search_async(principal, queries: List[str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run child vector search, image summary search, and BM25 concurrently via asyncio.gather."""
    cfg = settings()
    project_id = getattr(principal, "project_id", "default") or "default"

    all_ranked_lists: List[List[Dict[str, Any]]] = []
    image_hits_all: List[Dict[str, Any]] = []

    for q in queries:
        q_vec = await asyncio.to_thread(embed, q)
        vec_task = asyncio.to_thread(
            pgvector_search_db,
            principal.tenant,
            project_id,
            q_vec,
            principal.groups,
            principal.subject,
            cfg.vector_top_k,
        )
        img_task = asyncio.to_thread(
            pgvector_image_search,
            principal.tenant,
            project_id,
            q_vec,
            principal.groups,
            principal.subject,
            3,
        )
        bm25_task = asyncio.to_thread(
            bm25_search_db,
            principal.tenant,
            q,
            cfg.bm25_top_k,
            project_id,
        )
        vec_hits, img_hits, kw_hits = await asyncio.gather(vec_task, img_task, bm25_task)
        all_ranked_lists.append(vec_hits)
        all_ranked_lists.append(kw_hits)
        image_hits_all.extend(img_hits)

    rrf_scores, hit_map = rrf_fuse(all_ranked_lists, k=60)
    top_pids = sorted(rrf_scores, key=lambda pid: rrf_scores[pid], reverse=True)[: cfg.hybrid_top_k]

    parent_texts: Dict[str, str] = {}
    if top_pids:
        with connection() as conn:
            rows = conn.execute(
                "SELECT parent_id, content FROM parent_chunks WHERE tenant_id = %s AND parent_id = ANY(%s)",
                (principal.tenant, top_pids),
            ).fetchall()
            for r in rows:
                pid = r["parent_id"] if isinstance(r, dict) else r[0]
                content = r["content"] if isinstance(r, dict) else r[1]
                parent_texts[pid] = content

    recovered = []
    for pid in top_pids:
        item = dict(hit_map[pid])
        meta = dict(item.get("metadata") or {})
        if pid in parent_texts:
            meta["text"] = parent_texts[pid]
        item["metadata"] = meta
        item["rrf_score"] = rrf_scores[pid]
        recovered.append(item)

    # Deduplicate top 3 image summaries
    seen_img = set()
    unique_images = []
    for img in sorted(image_hits_all, key=lambda x: x.get("score", 0.0), reverse=True):
        url = (img.get("metadata") or {}).get("image_url") or img["id"]
        if url not in seen_img:
            seen_img.add(url)
            unique_images.append(img)
        if len(unique_images) >= 3:
            break

    return recovered, unique_images


def hybrid_retrieve_and_recover(principal, queries: List[str]) -> List[Dict[str, Any]]:
    """Synchronous wrapper returning fused + recovered parent passages."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        recovered, _ = asyncio.run(hybrid_search_async(principal, queries))
        return recovered
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        recovered, _ = pool.submit(asyncio.run, hybrid_search_async(principal, queries)).result()
        return recovered
