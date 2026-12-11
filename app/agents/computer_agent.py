"""Simular Sai Computer Use Agent with Persistent HITL Approval for SAAR v3."""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Literal, Optional

import httpx
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.auth import Principal
from app.config import settings
from app.core.bedrock import extract_thinking_and_text, get_reasoning_llm
from app.db.mongo import append_chat_message, list_agent_sessions, save_agent_session
from app.db.postgres import audit, connection

log = logging.getLogger("prodRag.computer_agent")


def _sai_headers() -> Dict[str, str]:
    api_key = settings().sai_api_key.strip()
    if not api_key:
        raise ValueError(
            "SAI_API_KEY is not configured. Set SAI_API_KEY (or SIMULA_API_KEY) in .env to use the Computer Use Agent."
        )
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _sai_base_url() -> str:
    return (settings().sai_api_url.strip() or "https://api.simular.ai").rstrip("/")


def _async_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0))


async def fetch_machines() -> List[Dict[str, Any]]:
    """GET {SAI_API_URL}/v1/agents/machines -> returns data.get('machines', [])."""
    async with _async_client() as client:
        resp = await client.get(f"{_sai_base_url()}/v1/agents/machines", headers=_sai_headers())
        resp.raise_for_status()
        data = resp.json()
        return data.get("machines", [])


async def poll_events(session_id: str, max_polls: int = 60) -> Dict[str, Any]:
    """Long-poll GET {SAI_API_URL}/v1/agents/events?sessionId={session_id}&wait=30 with cursor."""
    cursor: Optional[str] = None
    async with _async_client() as client:
        for _ in range(max_polls):
            params: Dict[str, Any] = {"sessionId": session_id, "wait": 30}
            if cursor:
                params["cursor"] = cursor
            resp = await client.get(
                f"{_sai_base_url()}/v1/agents/events",
                params=params,
                headers=_sai_headers(),
            )
            resp.raise_for_status()
            data = resp.json()
            cursor = data.get("cursor") or data.get("nextCursor") or cursor
            status_val = data.get("status", "")

            if status_val == "needs_approval":
                approval = data.get("approval")
                if not approval:
                    for ev in data.get("events", []):
                        if ev.get("type") == "data-approval-request":
                            approval = ev.get("data") or {}
                            break
                approval = approval or {}
                return {
                    "status": "needs_approval",
                    "sessionId": session_id,
                    "approvalId": approval.get("approvalId") or approval.get("id") or "",
                    "title": approval.get("title") or "Approval Required",
                    "description": approval.get("description") or "",
                    "approvalType": approval.get("approvalType") or approval.get("type") or "command",
                    "command": approval.get("command") or "",
                    "isLinkOnly": bool(approval.get("isLinkOnly", False)),
                    "approvalUrl": approval.get("approvalUrl"),
                }

            if status_val in ("idle", "completed"):
                return {
                    "status": status_val,
                    "sessionId": session_id,
                    "result": data.get("text") or "Task completed successfully.",
                }

    return {
        "status": "timeout",
        "sessionId": session_id,
        "result": "Polling exceeded maximum iterations.",
    }


# --- Pydantic Args Schemas ---

class ListMachinesArgs(BaseModel):
    pass


class RunComputerTaskArgs(BaseModel):
    task: str = Field(description="Natural language instruction for the remote computer agent.")
    machine_id: Optional[str] = Field(default=None, description="Target machineId; auto-selected if omitted.")
    session_id: Optional[str] = Field(default=None, description="Existing sessionId to continue.")


class ApproveComputerTaskArgs(BaseModel):
    session_id: str = Field(description="Active Simular Sai sessionId.")
    approval_id: Optional[str] = Field(default=None, description="Pending approvalId.")
    response: Optional[Literal["yes", "task", "no"]] = Field(
        default=None,
        description="'yes' = allow once, 'task' = allow similar for rest of task, 'no' = deny.",
    )
    wait_only: bool = Field(
        default=False,
        description="Set True when user completed a browser approvalUrl flow (isLinkOnly=True).",
    )


# --- 3 LangChain Tools ---

@tool(args_schema=ListMachinesArgs)
async def list_machines() -> str:
    """List available Simular Sai remote machines."""
    machines = await fetch_machines()
    payload: Dict[str, Any] = {"count": len(machines), "machines": machines}
    if not machines:
        payload["message"] = "No online machines found."
    return json.dumps(payload)


@tool(args_schema=RunComputerTaskArgs)
async def run_computer_task(
    task: str,
    machine_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Run or continue a task on a Simular Sai remote machine and poll until idle/completed or needs_approval."""
    target_machine_id = machine_id
    if not target_machine_id:
        machines = await fetch_machines()
        if not machines:
            return json.dumps({"status": "error", "error": "No available machines found."})
        target_machine_id = machines[0]["machineId"]

    active_session_id = session_id
    async with _async_client() as client:
        if not active_session_id:
            sess_resp = await client.post(
                f"{_sai_base_url()}/v1/agents/new-session",
                json={"machineId": target_machine_id, "channel": "api"},
                headers=_sai_headers(),
            )
            sess_resp.raise_for_status()
            active_session_id = sess_resp.json()["sessionId"]

        msg_resp = await client.post(
            f"{_sai_base_url()}/v1/agents/message",
            json={
                "machineId": target_machine_id,
                "sessionId": active_session_id,
                "message": task,
                "wait": False,
            },
            headers=_sai_headers(),
        )
        msg_resp.raise_for_status()

    outcome = await poll_events(active_session_id)
    return json.dumps({"machineId": target_machine_id, **outcome})


@tool(args_schema=ApproveComputerTaskArgs)
async def approve_computer_task(
    session_id: str,
    approval_id: Optional[str] = None,
    response: Optional[Literal["yes", "task", "no"]] = None,
    wait_only: bool = False,
) -> str:
    """Approve or deny a pending Simular Sai action, or resume polling after browser approval."""
    if not wait_only:
        if not approval_id or response not in ("yes", "task", "no"):
            raise ValueError("approval_id and response ('yes', 'task', 'no') are required when wait_only=False.")
        async with _async_client() as client:
            resp = await client.post(
                f"{_sai_base_url()}/v1/agents/approve",
                json={"approvalId": approval_id, "response": response},
                headers=_sai_headers(),
            )
            resp.raise_for_status()

    outcome = await poll_events(session_id)
    return json.dumps(outcome)


COMPUTER_TOOLS = [list_machines, run_computer_task, approve_computer_task]


async def _persist_outcome(
    principal: Principal,
    project_id: str,
    goal: str,
    outcome: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Persist session & pending_approval in MongoDB and Neon Postgres approvals."""
    session_id = outcome.get("sessionId")
    if not session_id:
        return None
    user_id = principal.user_id or principal.subject
    status_val = outcome.get("status", "completed")
    pending_approval = None
    pg_approval_id = None

    if status_val == "needs_approval":
        pending_approval = {
            "approval_id": outcome.get("approvalId", ""),
            "title": outcome.get("title", "Approval Required"),
            "description": outcome.get("description", ""),
            "approval_type": outcome.get("approvalType", "command"),
            "command": outcome.get("command", ""),
            "is_link_only": bool(outcome.get("isLinkOnly", False)),
            "approval_url": outcome.get("approvalUrl"),
        }
        with connection() as conn:
            row = conn.execute(
                "INSERT INTO approvals(tenant_id, project_id, requester, question, status) "
                "VALUES (%s, %s, %s, %s, 'pending') RETURNING id",
                (
                    principal.tenant,
                    project_id,
                    principal.subject,
                    f"[Computer Agent {session_id[:8]}] {pending_approval['title']}: {pending_approval['command']}",
                ),
            ).fetchone()
            pg_approval_id = str(row["id"])
            audit(
                conn,
                principal.subject,
                principal.tenant,
                "computer_approval_requested",
                {"session_id": session_id, "sai_approval_id": pending_approval["approval_id"], "pg_approval_id": pg_approval_id},
                project_id=project_id,
            )

    await save_agent_session(
        session_id=session_id,
        tenant_id=principal.tenant,
        project_id=project_id,
        actor=user_id,
        goal=goal,
        status=status_val,
        pending_approval_id=pending_approval["approval_id"] if pending_approval else None,
        steps=[{"status": status_val, "machine_id": outcome.get("machineId", ""), "pending_approval": pending_approval}],
    )
    return pending_approval


async def run_computer_agent(
    principal: Principal,
    question: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the Simular Sai Computer Use Agent powered directly by get_reasoning_llm()."""
    if not settings().sai_api_key.strip():
        return {
            "answer": (
                "Computer Use Agent is disabled because `SAI_API_KEY` is not set. "
                "Add `SAI_API_KEY=<your-simular-api-key>` to `.env` and restart the server to enable remote machine automation."
            ),
            "thinking": "",
            "sources": [],
            "status": "disabled",
            "approval_required": None,
        }

    project_id = getattr(principal, "project_id", "default") or "default"
    sessions = await list_agent_sessions(principal.tenant, project_id=project_id)
    active_sess = next((s for s in sessions if s.get("status") in ("active", "needs_approval")), None)
    sess_hint = f"Active sessionId: {active_sess['session_id']}" if active_sess else "No active session yet."

    sys_prompt = (
        "You are SAAR's Computer Use Agent powered by Simular Sai. "
        "Use `list_machines`, `run_computer_task`, and `approve_computer_task` to execute tasks on remote machines. "
        f"{sess_hint}\n"
        "If `run_computer_task` returns `status == 'needs_approval'`, stop immediately and explain the pending approval to the user."
    )

    try:
        llm = get_reasoning_llm().bind_tools(COMPUTER_TOOLS)
        tool_map = {t.name: t for t in COMPUTER_TOOLS}
        messages: List[Any] = [SystemMessage(content=sys_prompt), HumanMessage(content=question)]
        last_outcome: Dict[str, Any] = {}

        for _ in range(5):
            resp = await llm.ainvoke(messages)
            messages.append(resp)
            tcs = getattr(resp, "tool_calls", None) or []
            if not tcs:
                thinking, text = extract_thinking_and_text(resp)
                pending = await _persist_outcome(principal, project_id, question, last_outcome) if last_outcome else None
                return {
                    "answer": text,
                    "thinking": thinking,
                    "sources": [],
                    "status": last_outcome.get("status", "answered"),
                    "approval_required": (
                        {"type": "approval_required", "session_id": last_outcome.get("sessionId"), **pending}
                        if pending
                        else None
                    ),
                }
            for tc in tcs:
                fn = tool_map.get(tc["name"])
                res_str = await fn.ainvoke(tc.get("args", {})) if fn else json.dumps({"error": "unknown tool"})
                try:
                    parsed = json.loads(res_str)
                    if isinstance(parsed, dict) and "sessionId" in parsed:
                        last_outcome = parsed
                except Exception:
                    pass
                messages.append(ToolMessage(content=str(res_str), tool_call_id=tc["id"], name=tc["name"]))

        thinking, text = extract_thinking_and_text(messages[-1])
        pending = await _persist_outcome(principal, project_id, question, last_outcome) if last_outcome else None
        return {
            "answer": text,
            "thinking": thinking,
            "sources": [],
            "status": last_outcome.get("status", "answered"),
            "approval_required": (
                {"type": "approval_required", "session_id": last_outcome.get("sessionId"), **pending}
                if pending
                else None
            ),
        }
    except Exception as exc:
        log.warning("Computer agent failed (%s)", exc)
        return {
            "answer": f"Computer Use Agent encountered an error: {exc}",
            "thinking": "",
            "sources": [],
            "status": "error",
            "approval_required": None,
        }


async def approve_computer_task_handler(
    principal: Principal,
    project_id: str,
    session_id: str,
    approval_id: Optional[str] = None,
    response: Optional[Literal["yes", "task", "no"]] = None,
    wait_only: bool = False,
) -> Dict[str, Any]:
    """Handle POST /api/computer/approve: resume Simular Sai, update MongoDB, Neon approvals & chat_history."""
    res_str = await approve_computer_task.ainvoke({
        "session_id": session_id,
        "approval_id": approval_id,
        "response": response,
        "wait_only": wait_only,
    })
    outcome = json.loads(res_str)
    pending = await _persist_outcome(principal, project_id, f"Approval decision ({response or 'wait_only'})", outcome)

    with connection() as conn:
        if not wait_only and response:
            conn.execute(
                "UPDATE approvals SET status=%s, reviewer=%s, reviewed_at=now() "
                "WHERE tenant_id=%s AND project_id=%s AND status='pending' AND question LIKE %s",
                ("approved" if response in ("yes", "task") else "rejected", principal.subject, principal.tenant, project_id, f"%{session_id[:8]}%"),
            )

    summary_text = outcome.get("result") or (
        f"Action requires further approval: {pending['title']}" if pending else "Computer task resumed."
    )
    await append_chat_message(
        tenant_id=principal.tenant,
        project_id=project_id,
        conversation_id=session_id,
        role="assistant",
        content=summary_text,
    )

    return {
        "session_id": session_id,
        "status": outcome.get("status"),
        "result": outcome.get("result"),
        "approval_required": (
            {"type": "approval_required", "session_id": session_id, **pending}
            if pending
            else None
        ),
    }
