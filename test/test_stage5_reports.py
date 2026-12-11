import asyncio
import sys
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.auth import create_access_token
from app.db.mongo import upsert_document_artifact
from app.main import app
from app.reports.map_reduce import MindMapNode, build_map_reduce_graph


def test_collapse_loop_triggers_above_token_max_and_terminates():
    fake_cheap = MagicMock()

    async def _cheap_ainvoke(prompt: str):
        m = MagicMock()
        if "Condense and merge" in prompt:
            m.content = "Collapsed short summary."
        else:
            # Return ~300 chars (~75 tokens) per chunk so 6 chunks = ~450 tokens > token_max=150
            m.content = "Detailed summary point. " * 12
        return m

    fake_cheap.ainvoke = AsyncMock(side_effect=_cheap_ainvoke)

    fake_complex = MagicMock()
    final_msg = MagicMock()
    final_msg.content = "# Executive Summary\n\nSynthesized final report."
    fake_complex.ainvoke = AsyncMock(return_value=final_msg)

    with (
        patch("app.reports.map_reduce.get_cheap_llm", return_value=fake_cheap),
        patch("app.reports.map_reduce.get_complex_llm", return_value=fake_complex),
    ):
        g = build_map_reduce_graph(max_concurrency=2)
        out = asyncio.run(
            g.ainvoke({
                "chunks": [f"Chunk {i} content" for i in range(6)],
                "mode": "summary",
                "token_max": 150,
                "collapse_count": 0,
                "summaries": [],
                "collapsed_summaries": [],
            })
        )

    assert out["collapse_count"] >= 1
    assert "Executive Summary" in out["final_output"]
    fake_complex.ainvoke.assert_awaited_once()


def test_recursive_mindmap_node_3_levels():
    tree = MindMapNode(
        id="root",
        label="SAAR Enterprise AI",
        description="Root architecture",
        children=[
            MindMapNode(
                id="rag",
                label="Hybrid RAG",
                children=[
                    MindMapNode(
                        id="bm25",
                        label="Okapi BM25",
                        description="Alphanumeric code matching",
                        children=[
                            MindMapNode(id="leaf-1", label="FIN-209", description="Cap INR 18,500"),
                        ],
                    )
                ],
            )
        ],
    )
    dumped = tree.model_dump()
    restored = MindMapNode.model_validate(dumped)
    assert restored.children[0].children[0].children[0].id == "leaf-1"


def test_report_endpoints_caching_and_force_regenerate():
    doc_id = str(uuid.uuid4())
    token = create_access_token({
        "sub": "rep@saar.ai",
        "uid": "u-rep",
        "email": "rep@saar.ai",
        "tenant": "demo-workspace",
        "role": "member",
        "admin": False,
        "groups": ["workspace"],
    })
    headers = {"Authorization": f"Bearer {token}"}

    # Pre-seed cached summary, study_guide, and visual_graph in MongoDB
    asyncio.run(
        upsert_document_artifact(
            document_id=doc_id,
            tenant_id="demo-workspace",
            project_id="default",
            title="CachedDoc.pdf",
            summary="Cached executive summary.",
            study_guide="Cached study guide.",
            visual_graph={"id": "root", "label": "Cached Mind Map", "children": []},
        )
    )

    tc = TestClient(app)

    # 1. Cached hits should NOT call generators
    with (
        patch("app.api.reports.generate_summary", new=AsyncMock(side_effect=AssertionError("Should not regenerate"))),
        patch("app.api.reports.generate_study_guide", new=AsyncMock(side_effect=AssertionError("Should not regenerate"))),
        patch("app.api.reports.generate_visual_graph", new=AsyncMock(side_effect=AssertionError("Should not regenerate"))),
    ):
        r1 = tc.post(f"/api/reports/{doc_id}/summary", headers=headers, json={"project_id": "default"})
        assert r1.status_code == 200
        assert r1.json()["cached"] is True
        assert r1.json()["summary"] == "Cached executive summary."

        r2 = tc.post(f"/api/reports/{doc_id}/study-guide", headers=headers, json={"project_id": "default"})
        assert r2.status_code == 200
        assert r2.json()["cached"] is True

        r3 = tc.post(f"/api/reports/{doc_id}/visual-graph", headers=headers, json={"project_id": "default"})
        assert r3.status_code == 200
        assert r3.json()["cached"] is True

        r4 = tc.get(f"/api/reports/{doc_id}", headers=headers)
        assert r4.status_code == 200
        assert r4.json()["summary"] == "Cached executive summary."

    # 2. force_regenerate=True invokes generator and returns cached=False
    with patch("app.api.reports.generate_summary", new=AsyncMock(return_value="Fresh regenerated summary.")):
        r5 = tc.post(
            f"/api/reports/{doc_id}/summary",
            headers=headers,
            json={"project_id": "default", "force_regenerate": True},
        )
        assert r5.status_code == 200
        assert r5.json()["cached"] is False
        assert r5.json()["summary"] == "Fresh regenerated summary."
