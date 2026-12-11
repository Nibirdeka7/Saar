import asyncio
import sys
import uuid
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.rag_agent import build_rag_agent_graph, build_rag_tools
from app.agents.reflection import (
    BasicCritique,
    ReflectionFeedback,
    ReflectionOutput,
    build_advanced_reflection_graph,
    build_basic_reflection_graph,
)
from app.auth import Principal
from app.rag.context_offload import ContextOffloadWorkspace, cleanup_rag_folder
from app.rag.hybrid import bm25_search_db, rrf_fuse
from app.rag.reranker import refine_passages


def test_rrf_fusion_ranks_overlapping_hits_highest():
    dense = [
        {"id": "c1", "metadata": {"parent_id": "p1", "text": "alpha"}},
        {"id": "c2", "metadata": {"parent_id": "p2", "text": "beta"}},
    ]
    sparse = [
        {"id": "p2", "metadata": {"parent_id": "p2", "text": "beta"}},
        {"id": "p3", "metadata": {"parent_id": "p3", "text": "gamma"}},
    ]
    scores, hit_map = rrf_fuse([dense, sparse], k=60)
    assert scores["p2"] > scores["p1"]
    assert scores["p2"] > scores["p3"]
    assert set(hit_map.keys()) == {"p1", "p2", "p3"}


def test_bm25_alphanumeric_policy_code_matching():
    rows = [
        {
            "parent_id": "p-fin",
            "document_id": "d1",
            "title": "Handbook.md",
            "page_number": 1,
            "section": "FIN-209",
            "content": "Under Policy FIN-209, home-office equipment stipends are capped at INR 18,500.",
        },
        {
            "parent_id": "p-sec",
            "document_id": "d1",
            "title": "Handbook.md",
            "page_number": 2,
            "section": "SEC-402",
            "content": "Under Policy SEC-402, production AWS requires FIDO2 hardware MFA.",
        },
    ]

    class _FakeCursor:
        def fetchall(self):
            return rows

    class _FakeConn:
        def execute(self, *args, **kwargs):
            return _FakeCursor()

    class _FakeCtx:
        def __enter__(self):
            return _FakeConn()

        def __exit__(self, *args):
            return False

    with patch("app.rag.hybrid.connection", return_value=_FakeCtx()):
        hits = bm25_search_db("acme", "What is the cap in FIN-209?", top_k=5, project_id="proj-1")
    assert len(hits) == 1
    assert hits[0]["id"] == "p-fin"
    assert "18,500" in hits[0]["metadata"]["text"]


def test_max_context_chars_budgeting():
    passages = [
        {"score": 0.9, "metadata": {"document_id": "d1", "title": "T1", "page": 1, "text": "X" * 4000}},
        {"score": 0.8, "metadata": {"document_id": "d2", "title": "T2", "page": 2, "text": "Y" * 3000}},
        {"score": 0.7, "metadata": {"document_id": "d3", "title": "T3", "page": 3, "text": "Z" * 2000}},
        {"score": 0.1, "metadata": {"document_id": "d4", "title": "T4", "page": 4, "text": "W" * 100}},
    ]
    selected, sources = refine_passages(passages)
    assert len(selected) == 2
    assert len(sources) == 2
    assert sum(len(p["metadata"]["text"]) for p in selected) <= 7500


def test_context_offload_workspace_and_guaranteed_cleanup(tmp_path):
    async def _run():
        uid = "user@test.com"
        rid = uuid.uuid4().hex[:8]
        captured_root = None

        with pytest.raises(RuntimeError, match="boom"):
            async with cleanup_rag_folder(uid, rid, base_dir=tmp_path) as ws:
                captured_root = ws.root
                assert captured_root.is_dir()

                s_msg = ws.write_semantic_result(
                    "SEC-402",
                    [{"index": 1, "title": "Sec.pdf", "excerpt": "FIDO2 MFA required"}],
                    [{"image_url": "/static/images/a.png", "summary": "Arch diagram"}],
                )
                g_msg = ws.write_graph_result(["SEC-402"], ["SEC-402 -[REQUIRES]-> FIDO2"])
                assert "semantic_1.json" in s_msg
                assert "graph_1.txt" in g_msg
                assert ws.ls_files() == ["graph_1.txt", "semantic_1.json"]

                content = ws.read_file("semantic_1.json", start_line=1, end_line=20)
                assert "FIDO2 MFA required" in content

                matches = ws.grep_files("REQUIRES")
                assert len(matches) == 1
                assert matches[0]["file"] == "graph_1.txt"

                # Path traversal protection
                with pytest.raises(ValueError):
                    ws.read_file("../../etc/passwd")
                with pytest.raises(ValueError):
                    ws.read_file("/etc/passwd")

                raise RuntimeError("boom")

        assert captured_root is not None
        assert not captured_root.exists()

    asyncio.run(_run())


def test_reflection_schemas_and_graphs_compile(tmp_path):
    c = BasicCritique(depth_score=8, critique="Clear and accurate.")
    assert c.depth_score == 8

    ro = ReflectionOutput(
        answer="Draft answer",
        reflection=ReflectionFeedback(missing="Add citation", superfluous="None"),
        search_queries=["SEC-402 FIDO2"],
    )
    assert ro.search_queries == ["SEC-402 FIDO2"]

    basic_g = build_basic_reflection_graph()
    adv_g = build_advanced_reflection_graph()
    assert basic_g is not None
    assert adv_g is not None

    ws = ContextOffloadWorkspace("u1", "r1", base_dir=tmp_path)
    p = Principal(subject="u1@test.com", tenant="demo-workspace", user_id="u1", project_id="default")
    tools = build_rag_tools(ws, p, [], [], [])
    assert len(tools) == 5
    agent_g = build_rag_agent_graph(tools, use_reasoning=False)
    assert agent_g is not None
    ws.cleanup()
