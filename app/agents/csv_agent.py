"""CSV Data Analyst Agent powered by FastMCP + DuckDB + Matplotlib + get_reasoning_llm()."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool

from app.auth import Principal
from app.core.bedrock import extract_thinking_and_text, get_reasoning_llm
from app.mcp.csv_server import (
    generate_chart as _mcp_generate_chart,
    get_column_stats as _mcp_get_column_stats,
    inspect_csv as _mcp_inspect_csv,
    list_project_csvs as _mcp_list_project_csvs,
    query_csv as _mcp_query_csv,
)

log = logging.getLogger("prodRag.csv_agent")

CSV_AGENT_PROMPT = """You are SAAR's CSV Data Analyst Agent.
Analyze the user's quantitative question step-by-step using the CSV tools:
1. Call `list_project_csvs` to discover available CSV datasets.
2. Call `inspect_csv` and `get_column_stats` to verify column names and types.
3. Run read-only SQL via `query_csv` (referencing table `csv_data` or `read_csv_auto(...)`).
4. When a visualization helps, call `generate_chart` and ALWAYS embed the generated chart in your final Markdown response using `![title](chart_url)`."""


async def _load_mcp_tools(tenant_id: str, project_id: str) -> List[Any]:
    """Attempt loading tools via langchain-mcp-adapters; fall back to direct scoped wrappers if needed."""
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient

        server_path = str((Path(__file__).resolve().parents[1] / "mcp" / "csv_server.py").resolve())
        client = MultiServerMCPClient(
            {
                "csv_analyst": {
                    "command": sys.executable,
                    "args": [server_path],
                    "transport": "stdio",
                }
            }
        )
        return await client.get_tools()
    except Exception as exc:
        log.debug("MCP stdio adapter unavailable (%s); using direct scoped CSV tools.", exc)
        return _build_scoped_csv_tools(tenant_id, project_id)


def _build_scoped_csv_tools(tenant_id: str, project_id: str) -> List[Any]:
    @tool
    def list_project_csvs() -> dict:
        """List available CSV filenames in the current project."""
        return _mcp_list_project_csvs(tenant_id=tenant_id, project_id=project_id)

    @tool
    def inspect_csv(filename: str) -> dict:
        """Inspect columns, types, row count, and first 5 rows of a CSV."""
        return _mcp_inspect_csv(filename=filename, tenant_id=tenant_id, project_id=project_id)

    @tool
    def get_column_stats(filename: str, column: str) -> dict:
        """Get count, nulls, unique values, min, max, mean, median, and top categories."""
        return _mcp_get_column_stats(filename=filename, column=column, tenant_id=tenant_id, project_id=project_id)

    @tool
    def query_csv(filename: str, sql_query: str) -> dict:
        """Execute read-only DuckDB SQL against the CSV (use table name `csv_data`)."""
        return _mcp_query_csv(filename=filename, sql_query=sql_query, tenant_id=tenant_id, project_id=project_id)

    @tool
    def generate_chart(filename: str, sql_query: str, chart_type: str, x_col: str, y_col: str, title: str) -> dict:
        """Generate a PNG chart (`bar`, `line`, `pie`, `scatter`) and return `chart_url`."""
        return _mcp_generate_chart(
            filename=filename,
            sql_query=sql_query,
            chart_type=chart_type,
            x_col=x_col,
            y_col=y_col,
            title=title,
            tenant_id=tenant_id,
            project_id=project_id,
        )

    return [list_project_csvs, inspect_csv, get_column_stats, query_csv, generate_chart]


async def run_csv_agent(
    principal: Principal,
    question: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the CSV Data Analyst agent scoped to (tenant_id, project_id)."""
    project_id = getattr(principal, "project_id", "default") or "default"
    tools = _build_scoped_csv_tools(principal.tenant, project_id)
    tool_map = {t.name: t for t in tools}

    csv_list = _mcp_list_project_csvs(tenant_id=principal.tenant, project_id=project_id)["files"]
    if not csv_list:
        return {
            "answer": "No CSV files have been uploaded to this project yet. Upload a `.csv` file in Documents to analyze it.",
            "thinking": "",
            "sources": [],
            "tool_logs": [],
            "status": "no_evidence",
        }

    try:
        from langchain_core.messages import ToolMessage

        llm = get_reasoning_llm().bind_tools(tools)
        messages: List[Any] = [
            SystemMessage(content=CSV_AGENT_PROMPT + f"\n\nAvailable CSVs: {csv_list}"),
            HumanMessage(content=question),
        ]
        tool_logs: List[Dict[str, Any]] = []
        for _ in range(6):
            resp = await llm.ainvoke(messages)
            messages.append(resp)
            tcs = getattr(resp, "tool_calls", None) or []
            if not tcs:
                thinking, text = extract_thinking_and_text(resp)
                return {
                    "answer": text,
                    "thinking": thinking,
                    "sources": [],
                    "tool_logs": tool_logs,
                    "status": "answered",
                }
            for tc in tcs:
                fn = tool_map.get(tc["name"])
                res = await fn.ainvoke(tc.get("args", {})) if fn else f"Unknown tool: {tc['name']}"
                tool_logs.append({"tool": tc["name"], "status": "ok"})
                messages.append(ToolMessage(content=str(res), tool_call_id=tc["id"], name=tc["name"]))

        thinking, text = extract_thinking_and_text(messages[-1])
        return {"answer": text, "thinking": thinking, "sources": [], "tool_logs": tool_logs, "status": "answered"}
    except Exception as exc:
        log.warning("CSV agent LLM fallback (%s); returning schema summary.", exc)
        info = _mcp_inspect_csv(csv_list[0], tenant_id=principal.tenant, project_id=project_id)
        return {
            "answer": f"CSV `{info['filename']}` has {info['row_count']} rows and columns: {[c['name'] for c in info['columns']]}.",
            "thinking": "",
            "sources": [],
            "tool_logs": [],
            "status": "answered",
        }
