"""Cross-encoder reranking and context budgeting for SAAR v3."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.config import settings
from app.core.bedrock import rerank_documents


def rerank_passages(question: str, passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Rerank passages via Amazon Bedrock cohere.rerank-v3-5:0 with lexical overlap fallback."""
    if not passages:
        return []
    return rerank_documents(question, passages, top_n=settings().rerank_top_n)


def refine_passages(passages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Apply min_relevance=0.25 and max_context_chars=7500 budgeting, formatting numbered citations."""
    cfg = settings()
    relevant = [p for p in passages if float(p.get("score", 0.0)) >= cfg.min_relevance]

    selected: List[Dict[str, Any]] = []
    used_chars = 0
    for p in relevant:
        meta = p.get("metadata") or {}
        text = p.get("content") or meta.get("text", "")
        if used_chars + len(text) > cfg.max_context_chars and selected:
            break
        selected.append(p)
        used_chars += len(text)

    sources = []
    for i, p in enumerate(selected):
        meta = p.get("metadata") or {}
        text = p.get("content") or meta.get("text", "")
        sources.append({
            "index": i + 1,
            "document_id": meta.get("document_id", ""),
            "title": meta.get("title", "Document"),
            "page": meta.get("page", 1),
            "section": meta.get("section", ""),
            "chunk_type": meta.get("chunk_type", "child"),
            "image_url": meta.get("image_url", ""),
            "score": round(float(p.get("score", 0.0)), 3),
            "excerpt": text[:320],
        })
    return selected, sources
