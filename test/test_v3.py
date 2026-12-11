import asyncio
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from app.auth import create_access_token
from app.config import settings
from app.main import app
from app.mcp_server import mcp
from app.mongo import (
    append_chat_message,
    create_project,
    get_chat_history,
    get_document_artifact,
    list_projects,
    save_agent_session,
    upsert_document_artifact,
)
from app.neo4j_db import (
    get_project_visual_graph,
    query_graph_context,
    upsert_document_graph,
)

client = TestClient(app)


def test_mongo_projects_artifacts_and_sessions():
    async def _run():
        tenant = f"tenant-{uuid.uuid4().hex[:6]}"
        proj = await create_project(tenant, "Alpha Project", "Q4 Security")
        assert proj["project_id"].startswith("proj-")

        projs = await list_projects(tenant)
        assert any(p["project_id"] == "default" for p in projs)
        assert any(p["project_id"] == proj["project_id"] for p in projs)

        await upsert_document_artifact(
            document_id="doc-1",
            tenant_id=tenant,
            project_id=proj["project_id"],
            title="Policy.pdf",
            file_type="document",
            summary="Executive summary",
            study_guide="- Rule 1",
            visual_graph={"nodes": [{"id": "n1", "label": "Policy", "type": "Policy"}], "edges": []},
        )
        art = await get_document_artifact("doc-1", tenant)
        assert art is not None
        assert art["summary"] == "Executive summary"

        await append_chat_message(tenant, proj["project_id"], "conv-1", "assistant", "Answer", thinking="Step 1")
        hist = await get_chat_history(tenant, proj["project_id"], "conv-1")
        assert len(hist) == 1
        assert hist[0]["thinking"] == "Step 1"

        sess = await save_agent_session("sess-1", tenant, proj["project_id"], "user@test.com", "Audit logs")
        assert sess["session_id"] == "sess-1"

    asyncio.run(_run())


def test_neo4j_graph_tenant_and_rbac_isolation():
    async def _run():
        t1 = f"t1-{uuid.uuid4().hex[:6]}"
        t2 = f"t2-{uuid.uuid4().hex[:6]}"

        await upsert_document_graph(
            tenant_id=t1,
            project_id="proj-a",
            document_id="doc-a",
            owner_sub="alice@t1.com",
            allowed_groups=["engineering"],
            nodes=[
                {"id": "SEC-402", "label": "SEC-402", "type": "Policy"},
                {"id": "FIDO2", "label": "FIDO2 Hardware MFA", "type": "Control"},
            ],
            edges=[{"source": "SEC-402", "target": "FIDO2", "label": "REQUIRES"}],
        )

        # Authorized user in t1/proj-a sees the triple
        triples = await query_graph_context(t1, "proj-a", "FIDO2 SEC-402", ("engineering",), "bob@t1.com")
        assert len(triples) == 1
        assert "FIDO2" in triples[0]

        # Different tenant t2 sees nothing
        triples_t2 = await query_graph_context(t2, "proj-a", "FIDO2 SEC-402", ("engineering",), "bob@t2.com")
        assert triples_t2 == []

        # Unauthorized group in t1 sees nothing
        triples_unauth = await query_graph_context(t1, "proj-a", "FIDO2 SEC-402", ("sales",), "charlie@t1.com")
        assert triples_unauth == []

        vg = await get_project_visual_graph(t1, "proj-a", ("engineering",), "alice@t1.com")
        assert len(vg["nodes"]) == 2
        assert len(vg["edges"]) == 1

    asyncio.run(_run())


def test_v3_fastapi_routes_with_project_scoping():
    token = create_access_token({
        "sub": "v3tester@saar.ai",
        "uid": "u-123",
        "email": "v3tester@saar.ai",
        "tenant": "demo-workspace",
        "role": "admin",
        "admin": True,
        "groups": ["workspace", "admin"],
    })
    headers = {"Authorization": f"Bearer {token}", "X-Project-Id": "proj-v3"}

    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["project_id"] == "proj-v3"

    projs = client.get("/api/projects", headers=headers)
    assert projs.status_code == 200
    assert "projects" in projs.json()

    graph_res = client.get("/api/graph", headers=headers)
    assert graph_res.status_code == 200
    assert graph_res.json()["project_id"] == "proj-v3"

    sess_res = client.post(
        "/api/agent/sessions",
        headers=headers,
        json={"goal": "delete stale logs", "project_id": "proj-v3"},
    )
    assert sess_res.status_code == 200
    sess = sess_res.json()["session"]
    assert sess["status"] == "pending_approval"
    assert sess["pending_approval_id"] is not None


def test_fastmcp_tools_registered():
    async def _run():
        tools = await mcp.list_tools()
        names = {t.name for t in tools}
        assert {"search_knowledge", "query_knowledge_graph", "list_projects", "get_document_summary"} <= names

    asyncio.run(_run())
