"""SAAR v3 RAG Package — preserves v2 imports and exports v3 modules."""
from app.rag.graph_search import search_knowledge_graph
from app.rag.hybrid import (
    STOP_WORDS,
    bm25_search_db,
    hybrid_retrieve_and_recover,
    hybrid_search_async,
    pgvector_image_search,
    pgvector_search_db,
    rewrite_queries,
    rrf_fuse,
    tokenize,
)
from app.rag.reranker import refine_passages, rerank_passages


def _run_graph_query(tenant: str, project_id: str, query: str, groups, subject: str):
    import asyncio
    keywords = tokenize(query) or [query]
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(search_knowledge_graph(keywords, tenant, subject, project_id))
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, search_knowledge_graph(keywords, tenant, subject, project_id)).result()


def chat(p, question: str, history=None, use_reasoning: bool = False, enable_web_search: bool = False):
    from app.graph import chat as _chat
    return _chat(p, question, history=history, use_reasoning=use_reasoning, enable_web_search=enable_web_search)


__all__ = [
    "STOP_WORDS",
    "tokenize",
    "rewrite_queries",
    "pgvector_search_db",
    "pgvector_image_search",
    "bm25_search_db",
    "rrf_fuse",
    "hybrid_search_async",
    "hybrid_retrieve_and_recover",
    "search_knowledge_graph",
    "rerank_passages",
    "refine_passages",
    "_run_graph_query",
    "chat",
]
