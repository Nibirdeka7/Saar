"""SSE Streaming Chat API, Persistent Thinking History & Computer Approval Endpoint."""
from __future__ import annotations

import json
import uuid
from typing import Any, AsyncGenerator, Literal, Optional

import anyio
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.agents.computer_agent import approve_computer_task_handler
from app.agents.reflection import ReflectionMode
from app.agents.supervisor import supervisor_graph
from app.api.projects import verify_project_access
from app.auth import Principal, get_current_user
from app.config import settings
from app.db.mongo import append_chat_message, get_chat_history
from app.db.postgres import audit, connection
from app.guardrails import classify_input
from app.memory import history as pg_history, save_turn
from app.rag import chat as legacy_rag_chat

router = APIRouter(tags=["chat"])


class StreamChatRequest(BaseModel):
    project_id: str = Field(default="default", min_length=1, max_length=80)
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: Optional[uuid.UUID] = None
    reflection_mode: ReflectionMode = "none"
    use_reasoning: bool = True


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: Optional[uuid.UUID] = None
    project_id: Optional[str] = None
    use_reasoning: bool = False
    enable_web_search: bool = False


class ComputerApproveRequest(BaseModel):
    project_id: str = Field(default="default", min_length=1, max_length=80)
    session_id: str = Field(min_length=1, max_length=120)
    approval_id: Optional[str] = None
    response: Optional[Literal["yes", "task", "no"]] = None
    wait_only: bool = False


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


@router.post("/api/chat/stream")
async def stream_chat(
    body: StreamChatRequest,
    p: Principal = Depends(get_current_user),
):
    """SSE streaming endpoint emitting agent_selected, thinking, tool_call, content, approval_required, done."""
    await verify_project_access(p, body.project_id)
    conv_id = str(body.conversation_id or uuid.uuid4())
    effective_p = Principal(
        subject=p.subject,
        tenant=p.tenant,
        groups=p.groups,
        admin=p.admin,
        email=p.email,
        user_id=p.user_id,
        project_id=body.project_id,
    )

    prior = await get_chat_history(p.tenant, body.project_id, conversation_id=conv_id, limit=12)
    await append_chat_message(
        tenant_id=p.tenant,
        project_id=body.project_id,
        conversation_id=conv_id,
        role="user",
        content=body.message,
    )

    async def event_generator() -> AsyncGenerator[str, None]:
        final_state = await supervisor_graph.ainvoke({
            "principal": effective_p,
            "message": body.message,
            "history": prior,
            "reflection_mode": body.reflection_mode,
            "use_reasoning": body.use_reasoning,
        })

        agent_used = final_state.get("selected_agent") or "guardrail"
        yield _sse({"type": "agent_selected", "agent": agent_used})

        thinking = final_state.get("thinking") or ""
        if thinking:
            yield _sse({"type": "thinking", "delta": thinking})

        for tlog in final_state.get("tool_logs") or []:
            yield _sse({"type": "tool_call", "tool": tlog.get("tool", "tool"), "status": tlog.get("status", "done")})

        answer = final_state.get("answer") or ""
        if answer:
            # Stream answer in clean chunks for smooth UI rendering
            chunk_size = 180
            for idx in range(0, len(answer), chunk_size):
                yield _sse({"type": "content", "delta": answer[idx : idx + chunk_size]})

        approval_req = final_state.get("approval_required")
        if approval_req:
            yield _sse(approval_req)

        msg_id = str(uuid.uuid4())
        await append_chat_message(
            tenant_id=p.tenant,
            project_id=body.project_id,
            conversation_id=conv_id,
            role="assistant",
            content=answer,
            thinking=thinking,
            sources=final_state.get("sources") or [],
            agent_used=agent_used,
            reflection_mode=body.reflection_mode,
            message_id=msg_id,
        )
        yield _sse({
            "type": "done",
            "message_id": msg_id,
            "conversation_id": conv_id,
            "sources": final_state.get("sources") or [],
            "references": final_state.get("references") or [],
            "status": final_state.get("status", "answered"),
        })

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/api/chat/history")
async def chat_history_endpoint(
    project_id: str = "default",
    conversation_id: Optional[str] = None,
    p: Principal = Depends(get_current_user),
):
    """Return chronological chat messages with persisted `thinking` blocks."""
    await verify_project_access(p, project_id)
    messages = await get_chat_history(p.tenant, project_id, conversation_id=conversation_id, limit=100)
    return {"project_id": project_id, "messages": messages}


@router.post("/api/chat")
async def ask_non_streaming(body: AskRequest, p: Principal = Depends(get_current_user)):
    """Backward-compatible non-streaming JSON chat endpoint (used by scripts/benchmark_rag.py)."""
    reason = classify_input(body.question)
    if reason:
        with connection() as conn:
            audit(conn, p.subject, p.tenant, "guardrail_input_blocked", {"reason": reason})
        raise HTTPException(400, f"Input guardrail blocked this request ({reason}).")

    proj = (body.project_id or p.project_id or "default").strip()
    effective_p = Principal(
        subject=p.subject,
        tenant=p.tenant,
        groups=p.groups,
        admin=p.admin,
        email=p.email,
        user_id=p.user_id,
        project_id=proj,
    )

    if settings().hitl_enabled and any(x in body.question.lower() for x in ("delete", "export", "send to", "update policy")):
        with connection() as conn:
            row = conn.execute(
                "INSERT INTO approvals(tenant_id, project_id, requester, question, status) VALUES (%s,%s,%s,%s,'pending') RETURNING id",
                (p.tenant, proj, p.subject, body.question),
            ).fetchone()
            audit(conn, p.subject, p.tenant, "approval_requested", {"id": str(row["id"])}, project_id=proj)
        return {
            "answer": "This request requires administrator approval before any action. Open the Approvals tab to review it.",
            "sources": [],
            "thinking": "",
            "graph_context": [],
            "status": "pending_approval",
            "approval_id": str(row["id"]),
        }

    conversation_id = body.conversation_id or uuid.uuid4()
    prior = pg_history(p.tenant, conversation_id, project_id=proj)
    result = await anyio.to_thread.run_sync(
        lambda: legacy_rag_chat(
            effective_p,
            body.question,
            prior,
            use_reasoning=body.use_reasoning,
            enable_web_search=body.enable_web_search,
        )
    )
    save_turn(p.tenant, conversation_id, body.question, result["answer"], project_id=proj, thinking=result.get("thinking", ""))
    await append_chat_message(p.tenant, proj, str(conversation_id), "user", body.question)
    await append_chat_message(
        p.tenant, proj, str(conversation_id), "assistant", result["answer"],
        thinking=result.get("thinking", ""), sources=result.get("sources", []),
    )
    if result.get("answer") == "The response was blocked by the sensitive-data output guardrail.":
        with connection() as conn:
            audit(conn, p.subject, p.tenant, "guardrail_output_blocked", {"conversation_id": str(conversation_id)}, project_id=proj)
        result["status"] = "guardrail_blocked"
        result["sources"] = []
    return {**result, "conversation_id": str(conversation_id), "project_id": proj}


@router.post("/api/computer/approve")
async def computer_approve_endpoint(
    body: ComputerApproveRequest,
    p: Principal = Depends(get_current_user),
):
    """Approve/deny a paused Simular Sai Computer Agent action or resume polling."""
    await verify_project_access(p, body.project_id)
    try:
        return await approve_computer_task_handler(
            principal=p,
            project_id=body.project_id,
            session_id=body.session_id,
            approval_id=body.approval_id,
            response=body.response,
            wait_only=body.wait_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
