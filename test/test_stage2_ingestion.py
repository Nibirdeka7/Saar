import asyncio
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from app.auth import create_access_token
from app.main import app
from worker.graph_builder import (
    GraphExtractionSchema,
    GraphNode,
    GraphRelationship,
    build_cypher_merge_queries,
)
from worker.ingest import _build_parent_and_child_records
from worker.loaders import save_csv_document, strip_html_noise

client = TestClient(app)


def test_html_css_stripping_removes_noise():
    messy_html = """
    <html>
      <head>
        <style>
          body { background: #fff; color: #111; }
          .nav-item { display: flex; }
        </style>
        <script>console.log("secret tracker"); window.analytics = true;</script>
      </head>
      <body>
        <nav><a href="/">Home</a> | <a href="/login">Login</a></nav>
        <noscript>Enable JavaScript</noscript>
        <svg><circle cx="10" cy="10" r="5" /></svg>
        <main>
          <h1 style="color:red;">Enterprise Security Policy SEC-402</h1>
          <p style="font-size:14px;">All production AWS accounts require FIDO2 hardware MFA.</p>
        </main>
        <footer>Copyright 2026 NovaCore</footer>
      </body>
    </html>
    """
    cleaned = strip_html_noise(messy_html)
    assert "Enterprise Security Policy SEC-402" in cleaned
    assert "FIDO2 hardware MFA" in cleaned
    assert "background:" not in cleaned
    assert ".nav-item" not in cleaned
    assert "console.log" not in cleaned
    assert "Enable JavaScript" not in cleaned
    assert "Copyright 2026" not in cleaned
    assert "Home" not in cleaned


def test_parent_child_chunk_linking_and_multimodal_types():
    fake_embed = lambda text: [0.01] * 1024
    long_text = "## Policy SEC-402\n\n" + ("Hardware MFA is mandatory for production AWS access. " * 45)
    parents, children, full_text = _build_parent_and_child_records(
        doc_id="doc-123",
        tenant_id="acme",
        project_id="proj-1",
        user_id="u-1",
        acl_groups=["workspace"],
        title="Security.pdf",
        version=1,
        pages=[(1, long_text)],
        images=[{"summary": "Architecture diagram showing WAF -> ALB -> EC2", "image_url": "/static/images/doc-123_p1_1.png", "page": 1}],
        tables=[{"content": "| Role | MFA |\n| --- | --- |\n| Admin | FIDO2 |", "page": 1, "chunk_type": "pdf_table"}],
        embed_fn=fake_embed,
    )
    assert len(parents) >= 2
    assert len(children) >= 4
    parent_ids = {p["parent_id"] for p in parents}
    for c in children:
        assert c["parent_chunk_id"] in parent_ids
        assert c["tenant_id"] == "acme"
        assert c["project_id"] == "proj-1"

    chunk_types = {c["chunk_type"] for c in children}
    assert {"child", "image_summary", "pdf_table"} <= chunk_types
    img_chunk = next(c for c in children if c["chunk_type"] == "image_summary")
    assert img_chunk["image_url"] == "/static/images/doc-123_p1_1.png"


def test_csv_bypass_registers_without_pgvector():
    async def _run():
        csv_bytes = b"department,budget_inr,owner\nEngineering,500000,Alice\nSecurity,250000,Bob\n"
        tenant = f"t-{uuid.uuid4().hex[:6]}"
        doc_id = str(uuid.uuid4())
        rec = await save_csv_document(
            doc_id=doc_id,
            tenant_id=tenant,
            project_id="proj-csv",
            user_id="alice@acme.com",
            filename="budgets.csv",
            content=csv_bytes,
        )
        assert rec["file_type"] == "csv"
        assert rec["status"] == "completed"
        assert rec["column_metadata"]["columns"] == ["department", "budget_inr", "owner"]
        assert rec["column_metadata"]["row_count"] == 2
        saved_path = Path(rec["file_path"])
        assert saved_path.is_file()

    asyncio.run(_run())


def test_graph_extraction_schema_and_cypher_builder():
    schema = GraphExtractionSchema(
        nodes=[
            GraphNode(id="SEC-402", type="Policy"),
            GraphNode(id="FIDO2", type="Control"),
        ],
        relationships=[
            GraphRelationship(source="SEC-402", target="FIDO2", type="REQUIRES"),
        ],
    )
    label, node_qs, rel_qs = build_cypher_merge_queries(
        tenant_id="acme-corp",
        user_id="user-42",
        project_id="proj-sec",
        doc_id="doc-99",
        nodes=schema.nodes,
        relationships=schema.relationships,
    )
    assert label == "Tenant_acme_corp_Proj_proj_sec"
    assert len(node_qs) == 2
    assert len(rel_qs) == 1
    assert "MERGE (e:Entity:`Tenant_acme_corp_Proj_proj_sec`" in node_qs[0][0]
    assert node_qs[0][1]["tenant_id"] == "acme-corp"
    assert node_qs[0][1]["user_id"] == "user-42"
    assert node_qs[0][1]["project_id"] == "proj-sec"
    assert "MERGE (a)-[rel:RELATES" in rel_qs[0][0]
    assert rel_qs[0][1]["rel_type"] == "REQUIRES"


def test_projects_crud_and_multipart_csv_upload():
    token = create_access_token({
        "sub": "stage2@saar.ai",
        "uid": "u-stage2",
        "email": "stage2@saar.ai",
        "tenant": "demo-workspace",
        "role": "admin",
        "admin": True,
        "groups": ["workspace", "admin"],
    })
    headers = {"Authorization": f"Bearer {token}"}

    # 1. Create project
    res = client.post("/api/projects", headers=headers, json={"title": "Stage 2 Project"})
    assert res.status_code == 201
    proj_id = res.json()["project"]["project_id"]

    # 2. Rename project
    res = client.patch(f"/api/projects/{proj_id}", headers=headers, json={"title": "Renamed Stage 2"})
    assert res.status_code == 200
    assert res.json()["project"]["title"] == "Renamed Stage 2"

    # 3. Upload CSV via multipart /api/documents/upload (bypasses pgvector)
    res = client.post(
        "/api/documents/upload",
        headers=headers,
        data={"project_id": proj_id},
        files={"file": ("metrics.csv", b"col1,col2\n1,2\n", "text/csv")},
    )
    assert res.status_code == 201
    data = res.json()
    assert data["queued"] is False
    assert data["document"]["file_type"] == "csv"
    assert data["document"]["status"] == "completed"

    # 4. List documents in project
    res = client.get(f"/api/documents?project_id={proj_id}", headers=headers)
    assert res.status_code == 200
    assert any(d["title"] == "metrics.csv" for d in res.json()["documents"])

    # 5. Delete project (cascade cleanup)
    res = client.delete(f"/api/projects/{proj_id}", headers=headers)
    assert res.status_code == 200
    assert res.json()["deleted"] is True
