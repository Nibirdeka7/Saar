"""Multi-Agent Supervisor Router LangGraph for SAAR v3."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agents.computer_agent import run_computer_agent
from app.agents.csv_agent import run_csv_agent
from app.agents.rag_agent import run_rag_agent
from app.agents.reflection import ReflectionMode, apply_reflection
from app.auth import Principal
from app.core.bedrock import extract_thinking_and_text, get_cheap_llm, get_decision_llm
from app.db.mongo import list_agent_sessions
from app.db.postgres import audit, connection
from app.guardrails import check_output, classify_input
from app.mcp.csv_server import list_project_csvs

log = logging.getLogger("prodRag.supervisor")

AgentChoice = Literal["rag_agent", "csv_agent", "computer_agent", "general"]


class RouterDecision(BaseModel):
    selected_agent: AgentChoice = Field(
        description="Which specialist agent should handle the user's message."
    )
    reasoning: str = Field(description="Brief justification for selecting this agent.")


class SupervisorState(TypedDict, total=False):
    principal: Principal
    message: str
    history: List[Dict[str, Any]]
    reflection_mode: ReflectionMode
    use_reasoning: bool
    blocked_reason: Optional[str]
    selected_agent: AgentChoice
    router_reasoning: str
    has_csvs: bool
    has_active_computer_session: bool
    answer: str
    thinking: str
    sources: List[Dict[str, Any]]
    graph_context: List[str]
    references: List[str]
    tool_logs: List[Dict[str, Any]]
    approval_required: Optional[Dict[str, Any]]
    status: str


async def guardrail_input_node(state: SupervisorState) -> Dict[str, Any]:
    """Run SAAR input guardrail and log any blocked prompt injection to Neon audit_events."""
    msg = state.get("message", "")
    p = state["principal"]
    reason = classify_input(msg)
    if reason:
        project_id = getattr(p, "project_id", "default") or "default"
        try:
            with connection() as conn:
                audit(conn, p.subject, p.tenant, "guardrail_input_blocked", {"reason": reason}, project_id=project_id)
        except Exception as exc:
            log.debug("Audit log skipped: %s", exc)
        return {
            "blocked_reason": reason,
            "answer": f"Input guardrail blocked this request ({reason}).",
            "status": "guardrail_blocked",
        }
    return {"blocked_reason": None}


async def router_node(state: SupervisorState) -> Dict[str, Any]:
    """Route to rag_agent, csv_agent, computer_agent, or general using get_decision_llm()."""
    p = state["principal"]
    project_id = getattr(p, "project_id", "default") or "default"
    msg = state.get("message", "")

    csv_files = list_project_csvs(tenant_id=p.tenant, project_id=project_id).get("files", [])
    sessions = await list_agent_sessions(p.tenant, project_id=project_id)
    has_active_computer = any(s.get("status") in ("active", "needs_approval") for s in sessions)

    prompt = (
        "Route the user's message to exactly one specialist agent:\n"
        "- `csv_agent`: quantitative analysis, SQL, stats, charts, or questions about uploaded CSV datasets.\n"
        "- `computer_agent`: executing tasks on a remote computer/machine, opening apps, running shell commands, or approving computer actions.\n"
        "- `rag_agent`: questions about internal documents, policies, PDFs, web links, or knowledge graphs.\n"
        "- `general`: casual greetings or general conversational questions unrelated to project data.\n\n"
        f"Project context: has_csv_files={bool(csv_files)} ({csv_files}), "
        f"has_active_computer_session={has_active_computer}.\n"
        f"User message: {msg[:1000]}"
    )

    try:
        router = get_decision_llm().with_structured_output(RouterDecision)
        decision = await router.ainvoke(prompt)
        if isinstance(decision, RouterDecision):
            return {
                "selected_agent": decision.selected_agent,
                "router_reasoning": decision.reasoning,
                "has_csvs": bool(csv_files),
                "has_active_computer_session": has_active_computer,
            }
    except Exception as exc:
        log.debug("Router LLM fallback (%s); using heuristic.", exc)

    lower = msg.lower()
    if any(w in lower for w in ("csv", "chart", "plot", "graph", "average", "mean", "sum", "rows", "columns")) and csv_files:
        choice: AgentChoice = "csv_agent"
    elif has_active_computer or any(w in lower for w in ("machine", "computer", "desktop", "browser", "run on remote")):
        choice = "computer_agent"
    elif lower.strip() in ("hi", "hello", "hey", "thanks", "thank you"):
        choice = "general"
    else:
        choice = "rag_agent"

    return {
        "selected_agent": choice,
        "router_reasoning": "Heuristic fallback routing.",
        "has_csvs": bool(csv_files),
        "has_active_computer_session": has_active_computer,
    }


async def rag_agent_node(state: SupervisorState) -> Dict[str, Any]:
    res = await run_rag_agent(
        principal=state["principal"],
        question=state["message"],
        history=state.get("history"),
        use_reasoning=bool(state.get("use_reasoning", True)),
    )
    return {
        "answer": res.get("answer", ""),
        "thinking": res.get("thinking", ""),
        "sources": res.get("sources", []),
        "graph_context": res.get("graph_context", []),
        "tool_logs": res.get("tool_logs", []),
        "status": res.get("status", "answered"),
    }


async def reflection_node(state: SupervisorState) -> Dict[str, Any]:
    mode: ReflectionMode = state.get("reflection_mode", "none")
    res = await apply_reflection(
        question=state["message"],
        rag_result={
            "answer": state.get("answer", ""),
            "status": state.get("status", "answered"),
            "sources": state.get("sources", []),
        },
        reflection_mode=mode,
        principal=state["principal"],
    )
    return {
        "answer": res.get("answer", state.get("answer", "")),
        "references": res.get("references", []),
    }


async def csv_agent_node(state: SupervisorState) -> Dict[str, Any]:
    res = await run_csv_agent(state["principal"], state["message"], history=state.get("history"))
    return {
        "answer": res.get("answer", ""),
        "thinking": res.get("thinking", ""),
        "sources": res.get("sources", []),
        "tool_logs": res.get("tool_logs", []),
        "status": res.get("status", "answered"),
    }


async def computer_agent_node(state: SupervisorState) -> Dict[str, Any]:
    res = await run_computer_agent(state["principal"], state["message"], history=state.get("history"))
    return {
        "answer": res.get("answer", ""),
        "thinking": res.get("thinking", ""),
        "sources": res.get("sources", []),
        "approval_required": res.get("approval_required"),
        "status": res.get("status", "answered"),
    }


async def general_node(state: SupervisorState) -> Dict[str, Any]:
    try:
        resp = await get_cheap_llm().ainvoke(
            f"You are SAAR Enterprise AI. Reply helpfully and concisely to: {state['message']}"
        )
        _, text = extract_thinking_and_text(resp)
        return {"answer": text.strip(), "thinking": "", "sources": [], "status": "answered"}
    except Exception:
        return {
            "answer": "Hello! I am SAAR Enterprise AI. Ask me about your project documents, CSV data, or remote machine tasks.",
            "thinking": "",
            "sources": [],
            "status": "answered",
        }


async def guardrail_output_node(state: SupervisorState) -> Dict[str, Any]:
    """Redact PII or sensitive secrets before returning response."""
    raw = state.get("answer", "")
    checked = check_output(raw)
    if checked != raw:
        p = state["principal"]
        project_id = getattr(p, "project_id", "default") or "default"
        try:
            with connection() as conn:
                audit(conn, p.subject, p.tenant, "guardrail_output_blocked", {}, project_id=project_id)
        except Exception:
            pass
        return {"answer": checked, "status": "guardrail_blocked", "sources": []}
    return {"answer": checked}


def _route_after_guard(state: SupervisorState) -> str:
    return END if state.get("blocked_reason") else "router_node"


def _route_after_router(state: SupervisorState) -> str:
    return state.get("selected_agent", "rag_agent")


def build_supervisor_graph():
    g = StateGraph(SupervisorState)
    g.add_node("guardrail_input_node", guardrail_input_node)
    g.add_node("router_node", router_node)
    g.add_node("rag_agent", rag_agent_node)
    g.add_node("reflection_node", reflection_node)
    g.add_node("csv_agent", csv_agent_node)
    g.add_node("computer_agent", computer_agent_node)
    g.add_node("general", general_node)
    g.add_node("guardrail_output_node", guardrail_output_node)

    g.add_edge(START, "guardrail_input_node")
    g.add_conditional_edges(
        "guardrail_input_node",
        _route_after_guard,
        {"router_node": "router_node", END: END},
    )
    g.add_conditional_edges(
        "router_node",
        _route_after_router,
        {
            "rag_agent": "rag_agent",
            "csv_agent": "csv_agent",
            "computer_agent": "computer_agent",
            "general": "general",
        },
    )
    g.add_edge("rag_agent", "reflection_node")
    g.add_edge("reflection_node", "guardrail_output_node")
    g.add_edge("csv_agent", "guardrail_output_node")
    g.add_edge("computer_agent", "guardrail_output_node")
    g.add_edge("general", "guardrail_output_node")
    g.add_edge("guardrail_output_node", END)
    return g.compile()


supervisor_graph = build_supervisor_graph()
