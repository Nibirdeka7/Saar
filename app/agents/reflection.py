"""3-Mode Reflection Engine (none | basic | advanced Reflexion) for SAAR v3."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.auth import Principal
from app.core.bedrock import get_cheap_llm, get_complex_llm
from app.rag.hybrid import hybrid_search_async
from app.rag.reranker import refine_passages, rerank_passages
from app.web_search import web_search

log = logging.getLogger("prodRag.reflection")

ReflectionMode = Literal["none", "basic", "advanced"]


# --- Structured Schemas ---

class BasicCritique(BaseModel):
    depth_score: int = Field(ge=1, le=10)
    critique: str = Field(description="Concrete critique on depth, accuracy, clarity, and structure.")


class ReflectionFeedback(BaseModel):
    missing: str = Field(description="Important facts or perspectives missing from the current answer.")
    superfluous: str = Field(description="Unnecessary or repetitive content to trim.")


class ReflectionOutput(BaseModel):
    answer: str = Field(description="Current draft answer.")
    reflection: ReflectionFeedback
    search_queries: List[str] = Field(
        default_factory=list,
        description="Up to 3 targeted search queries to fill missing knowledge gaps.",
    )


# --- Basic Reflection Subgraph (critique_node -> revise_node) ---

class BasicState(TypedDict, total=False):
    question: str
    draft: str
    critique: str
    revised_answer: str


def build_basic_reflection_graph():
    async def critique_node(state: BasicState) -> Dict[str, Any]:
        try:
            critic = get_cheap_llm().with_structured_output(BasicCritique)
            res = await critic.ainvoke(
                f"Review this answer to '{state['question']}' for depth, accuracy, clarity, and structure.\n\n"
                f"Draft Answer:\n{state['draft']}"
            )
            return {"critique": res.critique if isinstance(res, BasicCritique) else str(res)}
        except Exception as exc:
            log.debug("Basic critic fallback (%s)", exc)
            return {"critique": "Ensure clear structure, concise citations, and direct alignment with the question."}

    async def revise_node(state: BasicState) -> Dict[str, Any]:
        try:
            editor = get_complex_llm()
            resp = await editor.ainvoke(
                f"Revise the draft answer using this critique:\n{state['critique']}\n\n"
                f"Question: {state['question']}\nDraft:\n{state['draft']}"
            )
            content = getattr(resp, "content", "")
            text = "".join(b.get("text", "") for b in content if isinstance(b, dict)) if isinstance(content, list) else str(content)
            return {"revised_answer": text.strip() or state["draft"]}
        except Exception:
            return {"revised_answer": state["draft"]}

    g = StateGraph(BasicState)
    g.add_node("critique_node", critique_node)
    g.add_node("revise_node", revise_node)
    g.add_edge(START, "critique_node")
    g.add_edge("critique_node", "revise_node")
    g.add_edge("revise_node", END)
    return g.compile()


# --- Advanced Reflexion Cyclic Graph (max_iterations=2) ---

class AdvancedState(TypedDict, total=False):
    question: str
    answer: str
    principal: Any
    reflection: Dict[str, str]
    search_queries: List[str]
    search_results: List[Dict[str, str]]
    references: List[str]
    iteration: int
    max_iterations: int


def build_advanced_reflection_graph():
    async def initial_reflection_node(state: AdvancedState) -> Dict[str, Any]:
        it = state.get("iteration", 0) + 1
        try:
            reflector = get_complex_llm().with_structured_output(ReflectionOutput)
            res = await reflector.ainvoke(
                "Critique the draft answer below. Identify missing details and superfluous text, "
                "and propose up to 2 targeted search queries to verify or enrich missing facts.\n\n"
                f"Question: {state['question']}\n\nDraft Answer:\n{state['answer']}"
            )
            if isinstance(res, ReflectionOutput):
                return {
                    "answer": res.answer or state["answer"],
                    "reflection": res.reflection.model_dump(),
                    "search_queries": res.search_queries[:2],
                    "iteration": it,
                }
        except Exception as exc:
            log.debug("Advanced reflection fallback (%s)", exc)
        return {
            "reflection": {"missing": "", "superfluous": ""},
            "search_queries": [],
            "iteration": it,
        }

    async def execute_search_node(state: AdvancedState) -> Dict[str, Any]:
        queries = state.get("search_queries") or []
        results: List[Dict[str, str]] = list(state.get("search_results") or [])
        refs: List[str] = list(state.get("references") or [])
        principal = state.get("principal")

        for q in queries:
            web_hits = web_search(q, num_results=2)
            if web_hits:
                for h in web_hits:
                    results.append({"title": h["title"], "url": h["url"], "snippet": h["snippet"]})
                    if h["url"] and h["url"] not in refs:
                        refs.append(h["url"])
            elif principal is not None:
                recovered, _ = await hybrid_search_async(principal, [q])
                ranked = rerank_passages(q, recovered)
                _, sources = refine_passages(ranked)
                for s in sources[:2]:
                    results.append({"title": s["title"], "url": "", "snippet": s["excerpt"]})

        return {"search_results": results, "references": refs}

    async def revision_node(state: AdvancedState) -> Dict[str, Any]:
        results = state.get("search_results") or []
        refs = state.get("references") or []
        if not results:
            return {"answer": state["answer"]}

        evidence_block = "\n".join(
            f"[{i + 1}] {r['title']} ({r['url']}): {r['snippet']}"
            for i, r in enumerate(results[:6])
        )
        try:
            editor = get_complex_llm()
            resp = await editor.ainvoke(
                "Revise the answer to address missing points, remove superfluous text, and cite new evidence "
                "inline as [1], [2].\n\n"
                f"Question: {state['question']}\n"
                f"Current Answer: {state['answer']}\n"
                f"Missing: {state.get('reflection', {}).get('missing', '')}\n"
                f"Superfluous: {state.get('reflection', {}).get('superfluous', '')}\n\n"
                f"Additional Evidence:\n{evidence_block}"
            )
            content = getattr(resp, "content", "")
            text = "".join(b.get("text", "") for b in content if isinstance(b, dict)) if isinstance(content, list) else str(content)
            revised = text.strip() or state["answer"]
            if refs:
                ref_lines = "\n".join(f"[{i + 1}] {u}" for i, u in enumerate(refs))
                revised = f"{revised}\n\n### References\n{ref_lines}"
            return {"answer": revised}
        except Exception:
            return {"answer": state["answer"]}

    def should_continue(state: AdvancedState) -> str:
        if state.get("iteration", 0) >= state.get("max_iterations", 2):
            return END
        if not state.get("search_queries"):
            return END
        return "execute_search_node"

    g = StateGraph(AdvancedState)
    g.add_node("initial_reflection_node", initial_reflection_node)
    g.add_node("execute_search_node", execute_search_node)
    g.add_node("revision_node", revision_node)
    g.add_edge(START, "initial_reflection_node")
    g.add_conditional_edges(
        "initial_reflection_node",
        should_continue,
        {"execute_search_node": "execute_search_node", END: END},
    )
    g.add_edge("execute_search_node", "revision_node")
    g.add_edge("revision_node", "initial_reflection_node")
    return g.compile()


async def apply_reflection(
    question: str,
    rag_result: Dict[str, Any],
    reflection_mode: ReflectionMode = "none",
    principal: Optional[Principal] = None,
) -> Dict[str, Any]:
    """Apply 'none', 'basic', or 'advanced' reflection to a RAG agent response."""
    if reflection_mode == "none" or rag_result.get("status") == "no_evidence":
        return {**rag_result, "reflection_mode": "none", "references": []}

    if reflection_mode == "basic":
        graph = build_basic_reflection_graph()
        out = await graph.ainvoke({"question": question, "draft": rag_result.get("answer", "")})
        return {
            **rag_result,
            "answer": out.get("revised_answer", rag_result.get("answer", "")),
            "critique": out.get("critique", ""),
            "reflection_mode": "basic",
            "references": [],
        }

    if reflection_mode == "advanced":
        graph = build_advanced_reflection_graph()
        out = await graph.ainvoke({
            "question": question,
            "answer": rag_result.get("answer", ""),
            "principal": principal,
            "search_results": [],
            "references": [],
            "iteration": 0,
            "max_iterations": 2,
        })
        return {
            **rag_result,
            "answer": out.get("answer", rag_result.get("answer", "")),
            "reflection": out.get("reflection", {}),
            "references": out.get("references", []),
            "reflection_mode": "advanced",
        }

    return {**rag_result, "reflection_mode": "none", "references": []}
