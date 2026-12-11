from typing import Any, List, TypedDict
from langgraph.graph import END, START, StateGraph

from app.aws import answer_with_reasoning
from app.guardrails import check_input, check_output
from app.observability import trace
from app.rag import (
    _run_graph_query,
    hybrid_retrieve_and_recover,
    refine_passages,
    rerank_passages,
    rewrite_queries,
)
from app.web_search import web_search


class State(TypedDict, total=False):
    question: str
    queries: list
    principal: Any
    candidates: list
    passages: list
    sources: list
    graph_context: list
    web_results: list
    answer: str
    thinking: str
    status: str
    history: list
    use_reasoning: bool
    enable_web_search: bool


@trace("guard")
def guard(s: State):
    return {"question": check_input(s["question"])}


@trace("rewrite")
def rewrite(s: State):
    return {"queries": rewrite_queries(s["question"], s.get("history", []))}


@trace("retrieve")
def retrieve(s: State):
    p = s["principal"]
    queries = s.get("queries", [s["question"]])
    candidates = hybrid_retrieve_and_recover(p, queries)
    project_id = getattr(p, "project_id", "default") or "default"
    graph_triples: List[str] = _run_graph_query(
        p.tenant, project_id, s["question"], p.groups, p.subject
    )
    return {"candidates": candidates, "graph_context": graph_triples}


@trace("rerank")
def rerank(s: State):
    ranked = rerank_passages(s["question"], s.get("candidates", []))
    selected, sources = refine_passages(ranked)
    return {"passages": selected, "sources": sources}


@trace("reflect")
def reflect(s: State):
    """Advanced reflection: optionally augment with Exa/Tavily web search when enabled and local evidence is missing."""
    if s.get("passages") or not s.get("enable_web_search"):
        return {"web_results": []}

    hits = web_search(s["question"], num_results=3)
    if not hits:
        return {"web_results": []}

    web_passages = []
    web_sources = []
    for i, h in enumerate(hits, start=1):
        web_passages.append({
            "score": 0.6,
            "metadata": {
                "document_id": h["url"],
                "title": f"[Web: {h['provider']}] {h['title']}",
                "page": 1,
                "section": h["url"],
                "text": h["snippet"],
            },
        })
        web_sources.append({
            "index": i,
            "document_id": h["url"],
            "title": f"[Web: {h['provider']}] {h['title']}",
            "page": 1,
            "section": h["url"],
            "score": 0.6,
            "excerpt": h["snippet"][:320],
        })
    return {"passages": web_passages, "sources": web_sources, "web_results": hits}


def route(s: State):
    return "generate" if s.get("passages") else "no_evidence"


@trace("no_evidence")
def no_evidence(s: State):
    return {
        "answer": "I could not find supporting evidence in documents you are authorized to access.",
        "thinking": "",
        "status": "no_evidence",
    }


@trace("generate")
def generate(s: State):
    blocks = []
    for i, h in enumerate(s["passages"]):
        meta = h["metadata"]
        sec = f", Section: {meta['section']}" if meta.get("section") else ""
        blocks.append(
            f"[{i + 1}] {meta.get('title', 'Document')} (Page {meta.get('page', 1)}{sec}):\n"
            f"{meta.get('text', '')}"
        )

    graph_ctx = s.get("graph_context") or []
    if graph_ctx:
        blocks.append("KNOWLEDGE GRAPH RELATIONSHIPS:\n" + "\n".join(f"- {t}" for t in graph_ctx))

    evidence = "\n\n".join(blocks)
    ans, thinking = answer_with_reasoning(
        s["question"],
        evidence,
        s.get("history", []),
        use_reasoning=bool(s.get("use_reasoning", False)),
    )
    return {"answer": ans, "thinking": thinking, "status": "answered"}


@trace("validate")
def validate(s: State):
    return {"answer": check_output(s["answer"])}


def make_graph():
    g = StateGraph(State)
    for name, fn in [
        ("guard", guard),
        ("rewrite", rewrite),
        ("retrieve", retrieve),
        ("rerank", rerank),
        ("reflect", reflect),
        ("no_evidence", no_evidence),
        ("generate", generate),
        ("validate", validate),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "guard")
    g.add_edge("guard", "rewrite")
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "reflect")
    g.add_conditional_edges(
        "reflect", route, {"generate": "generate", "no_evidence": "no_evidence"}
    )
    g.add_edge("generate", "validate")
    g.add_edge("validate", END)
    g.add_edge("no_evidence", END)
    return g.compile()


graph = make_graph()


@trace("chat")
def chat(
    p,
    question: str,
    history=None,
    use_reasoning: bool = False,
    enable_web_search: bool = False,
):
    r = graph.invoke({
        "principal": p,
        "question": question,
        "history": history or [],
        "use_reasoning": use_reasoning,
        "enable_web_search": enable_web_search,
    })
    return {
        "answer": r["answer"],
        "sources": r.get("sources", []),
        "status": r.get("status", "answered"),
        "thinking": r.get("thinking", ""),
        "graph_context": r.get("graph_context", []),
    }
