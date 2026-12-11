"""Map-Reduce + Recursive Collapse LangGraph Pipeline for Summary, Study Guide & Visual Mind Map."""
from __future__ import annotations

import asyncio
import logging
import operator
import re
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from app.core.bedrock import extract_thinking_and_text, get_cheap_llm, get_complex_llm
from app.db.postgres import connection

log = logging.getLogger("prodRag.reports")


class MindMapNode(BaseModel):
    id: str
    label: str
    description: str | None = None
    children: list["MindMapNode"] = Field(default_factory=list)


MindMapNode.model_rebuild()


def _estimate_tokens(texts: List[str]) -> int:
    """Approximate token count (~4 chars per token)."""
    return sum(max(len(t) // 4, 1) for t in texts)


def load_parent_chunks(doc_id: str, tenant_id: str, project_id: str = "default") -> List[str]:
    """Fetch all ordered parent_chunks for a document_id from Neon Postgres."""
    with connection() as conn:
        rows = conn.execute(
            """SELECT content FROM parent_chunks
               WHERE document_id = %s AND tenant_id = %s AND (project_id = %s OR project_id = 'default')
               ORDER BY page_number ASC, parent_id ASC""",
            (doc_id, tenant_id, project_id),
        ).fetchall()
    return [r["content"] for r in rows if r.get("content")]


# --- Map-Reduce + Collapse LangGraph ---

class MapReduceState(TypedDict, total=False):
    chunks: List[str]
    mode: Literal["summary", "study_guide"]
    token_max: int
    collapse_count: int
    summaries: Annotated[List[str], operator.add]
    collapsed_summaries: List[str]
    final_output: str


class MapChunkInput(TypedDict):
    chunk: str
    mode: Literal["summary", "study_guide"]


def build_map_reduce_graph(max_concurrency: int = 4):
    """Build a reusable LangGraph StateGraph with Send parallel map, recursive collapse, and reduce."""
    sem = asyncio.Semaphore(max_concurrency)

    def fan_out_chunks(state: MapReduceState):
        mode = state.get("mode", "summary")
        return [Send("map_node", {"chunk": c, "mode": mode}) for c in state.get("chunks", [])]

    async def map_node(state: MapChunkInput) -> Dict[str, Any]:
        chunk = state["chunk"]
        mode = state.get("mode", "summary")
        instruction = (
            "Extract concise key points, arguments, and facts from this document section."
            if mode == "summary"
            else "Extract core concepts, definitions, rules, examples, and relationships from this document section."
        )
        async with sem:
            try:
                resp = await get_cheap_llm().ainvoke(f"{instruction}\n\nSection:\n{chunk}")
                _, text = extract_thinking_and_text(resp)
                return {"summaries": [text.strip() or chunk[:400]]}
            except Exception as exc:
                log.debug("Map LLM fallback (%s)", exc)
                return {"summaries": [chunk[:400].strip()]}

    def collect_summaries(state: MapReduceState) -> Dict[str, Any]:
        # On first entry after fan-out, seed collapsed_summaries from mapped summaries
        if not state.get("collapsed_summaries"):
            return {"collapsed_summaries": list(state.get("summaries", []))}
        return {}

    def check_collapse_or_reduce(state: MapReduceState) -> str:
        items = state.get("collapsed_summaries") or []
        token_max = state.get("token_max", 3500)
        if len(items) > 1 and _estimate_tokens(items) > token_max:
            return "collapse_node"
        return "reduce_node"

    async def collapse_node(state: MapReduceState) -> Dict[str, Any]:
        items = state.get("collapsed_summaries") or []
        token_max = state.get("token_max", 3500)
        batch_char_limit = max(token_max * 2, 1000)

        batches: List[List[str]] = []
        current_batch: List[str] = []
        current_chars = 0
        for item in items:
            if current_batch and current_chars + len(item) > batch_char_limit:
                batches.append(current_batch)
                current_batch = [item]
                current_chars = len(item)
            else:
                current_batch.append(item)
                current_chars += len(item)
        if current_batch:
            batches.append(current_batch)

        # Guarantee progress if a single batch still holds all items
        if len(batches) == 1 and len(batches[0]) > 1:
            mid = len(batches[0]) // 2
            batches = [batches[0][:mid], batches[0][mid:]]

        collapsed: List[str] = []
        for batch in batches:
            joined = "\n\n---\n\n".join(batch)
            async with sem:
                try:
                    resp = await get_cheap_llm().ainvoke(
                        "Condense and merge these partial notes into a single tighter summary without losing key facts:\n\n"
                        f"{joined}"
                    )
                    _, text = extract_thinking_and_text(resp)
                    collapsed.append(text.strip() or joined[:800])
                except Exception:
                    collapsed.append(joined[: max(len(joined) // 2, 300)])

        return {
            "collapsed_summaries": collapsed,
            "collapse_count": state.get("collapse_count", 0) + 1,
        }

    async def reduce_node(state: MapReduceState) -> Dict[str, Any]:
        items = state.get("collapsed_summaries") or state.get("summaries") or []
        combined = "\n\n".join(items)
        mode = state.get("mode", "summary")
        if mode == "summary":
            prompt = (
                "Synthesize a concise, executive Markdown summary with:\n"
                "1. **Overview**\n2. **Key Arguments & Policies**\n3. **Conclusions**\n\n"
                f"Source Notes:\n{combined}"
            )
        else:
            prompt = (
                "Synthesize a structured Markdown study guide with:\n"
                "1. **Core Concepts**\n2. **Definitions**\n3. **Practical Examples**\n"
                "4. **Relationships**\n5. **Key Takeaways**\n\n"
                f"Source Notes:\n{combined}"
            )
        try:
            resp = await get_complex_llm().ainvoke(prompt)
            _, text = extract_thinking_and_text(resp)
            return {"final_output": text.strip() or combined}
        except Exception as exc:
            log.debug("Reduce LLM fallback (%s)", exc)
            return {"final_output": combined}

    g = StateGraph(MapReduceState)
    g.add_node("map_node", map_node)
    g.add_node("collect_summaries", collect_summaries)
    g.add_node("collapse_node", collapse_node)
    g.add_node("reduce_node", reduce_node)

    g.add_conditional_edges(START, fan_out_chunks, ["map_node"])
    g.add_edge("map_node", "collect_summaries")
    g.add_conditional_edges(
        "collect_summaries",
        check_collapse_or_reduce,
        {"collapse_node": "collapse_node", "reduce_node": "reduce_node"},
    )
    g.add_edge("collapse_node", "collect_summaries")
    g.add_edge("reduce_node", END)
    return g.compile()


map_reduce_graph = build_map_reduce_graph()


async def generate_summary(
    doc_id: str,
    tenant_id: str,
    project_id: str = "default",
    token_max: int = 3500,
) -> str:
    chunks = load_parent_chunks(doc_id, tenant_id, project_id)
    if not chunks:
        raise ValueError(f"No parent chunks found for document '{doc_id}'.")
    out = await map_reduce_graph.ainvoke({
        "chunks": chunks,
        "mode": "summary",
        "token_max": token_max,
        "collapse_count": 0,
        "summaries": [],
        "collapsed_summaries": [],
    })
    return out["final_output"]


async def generate_study_guide(
    doc_id: str,
    tenant_id: str,
    project_id: str = "default",
    token_max: int = 3500,
) -> str:
    chunks = load_parent_chunks(doc_id, tenant_id, project_id)
    if not chunks:
        raise ValueError(f"No parent chunks found for document '{doc_id}'.")
    out = await map_reduce_graph.ainvoke({
        "chunks": chunks,
        "mode": "study_guide",
        "token_max": token_max,
        "collapse_count": 0,
        "summaries": [],
        "collapsed_summaries": [],
    })
    return out["final_output"]


async def generate_visual_graph(
    doc_id: str,
    tenant_id: str,
    project_id: str = "default",
    study_guide: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a 3-level recursive MindMapNode JSON structure from the document's study guide."""
    guide_text = (study_guide or "").strip()
    if not guide_text:
        guide_text = await generate_study_guide(doc_id, tenant_id, project_id)

    try:
        structured = get_complex_llm().with_structured_output(MindMapNode)
        node = await structured.ainvoke(
            "Convert this study guide into a 3-level hierarchical educational mind map "
            "(Root -> Major Themes -> Specific Concepts/Rules).\n\n"
            f"Study Guide:\n{guide_text[:6000]}"
        )
        if isinstance(node, MindMapNode):
            return node.model_dump()
    except Exception as exc:
        log.debug("MindMap LLM fallback (%s); building deterministic 3-level mind map.", exc)

    # Deterministic 3-level fallback
    headings = [h.lstrip("#* ").strip() for h in guide_text.splitlines() if h.strip().startswith(("#", "**"))][:4]
    if not headings:
        headings = ["Core Concepts", "Key Rules", "Takeaways"]
    children = []
    for i, h in enumerate(headings, start=1):
        children.append(
            MindMapNode(
                id=f"topic-{i}",
                label=h[:60],
                description=f"Section covering {h[:40]}",
                children=[
                    MindMapNode(
                        id=f"topic-{i}-detail-1",
                        label=f"{h[:30]} Detail",
                        description="Key supporting detail from document.",
                        children=[],
                    )
                ],
            )
        )
    root = MindMapNode(
        id=f"doc-{doc_id[:8]}",
        label="Document Mind Map",
        description="3-level structured knowledge overview",
        children=children,
    )
    return root.model_dump()
