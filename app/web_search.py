"""Free Web Search module for SAAR v3 Advanced Reflection.

Uses Exa (EXA_API_KEY) with automatic Tavily (TAVILY_API_KEY) fallback.
"""
from __future__ import annotations

import logging
from typing import Dict, List

from app.config import settings

log = logging.getLogger("prodRag.web_search")


def web_search(query: str, num_results: int = 3) -> List[Dict[str, str]]:
    """Search the web using Exa first, falling back to Tavily."""
    cfg = settings()

    if cfg.exa_api_key.strip():
        try:
            from exa_py import Exa

            exa = Exa(api_key=cfg.exa_api_key.strip())
            res = exa.search_and_contents(query, num_results=num_results, text={"max_characters": 800})
            hits = []
            for r in getattr(res, "results", []):
                hits.append({
                    "title": getattr(r, "title", "") or "Web Result",
                    "url": getattr(r, "url", ""),
                    "snippet": (getattr(r, "text", "") or "")[:600],
                    "provider": "exa",
                })
            if hits:
                return hits
        except Exception as exc:
            log.warning("Exa search failed (%s); trying Tavily fallback.", exc)

    if cfg.tavily_api_key.strip():
        try:
            from tavily import TavilyClient

            tv = TavilyClient(api_key=cfg.tavily_api_key.strip())
            res = tv.search(query=query, max_results=num_results)
            hits = []
            for r in res.get("results", []):
                hits.append({
                    "title": r.get("title", "Web Result"),
                    "url": r.get("url", ""),
                    "snippet": (r.get("content", "") or "")[:600],
                    "provider": "tavily",
                })
            return hits
        except Exception as exc:
            log.warning("Tavily search failed (%s).", exc)

    return []
