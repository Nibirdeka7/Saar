import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import settings
from app.core.bedrock import (
    extract_thinking_and_text,
    get_cheap_llm,
    get_complex_llm,
    get_decision_llm,
    get_embeddings,
    get_reasoning_llm,
    get_vision_llm,
    rerank_documents,
)
from app.core.model_router import DecisionRubric, select_model_for_input
from app.db.neo4j_client import format_tenant_project_label


def test_stage1_config_defaults():
    cfg = settings()
    assert cfg.bedrock_decision_model == "amazon.nova-lite-v1:0"
    assert cfg.bedrock_cheap_model == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert cfg.bedrock_complex_model == "us.anthropic.claude-sonnet-4-6"
    assert cfg.bedrock_reasoning_model == "us.anthropic.claude-sonnet-4-6"
    assert cfg.bedrock_vision_model == "us.anthropic.claude-sonnet-4-6"
    assert cfg.bedrock_embed_model == "amazon.titan-embed-text-v2:0"
    assert cfg.bedrock_rerank_model == "cohere.rerank-v3-5:0"
    assert cfg.embed_dim == 1024
    assert cfg.parent_chunk_size == 1800
    assert cfg.child_chunk_size == 400
    assert cfg.min_relevance == 0.25
    assert cfg.max_context_chars == 7500


def test_bedrock_factory_initialization():
    assert get_decision_llm().model_id == "amazon.nova-lite-v1:0"
    assert get_cheap_llm().model_id == "us.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert get_complex_llm().model_id == "us.anthropic.claude-sonnet-4-6"
    reasoning = get_reasoning_llm()
    assert reasoning.model_id == "us.anthropic.claude-sonnet-4-6"
    assert reasoning.additional_model_request_fields["thinking"]["budget_tokens"] == 2048
    assert get_vision_llm().model_id == "us.anthropic.claude-sonnet-4-6"
    assert get_embeddings().model_id == "amazon.titan-embed-text-v2:0"


def test_extract_thinking_and_text_blocks():
    # 1. Plain string
    thinking, text = extract_thinking_and_text("Hello world")
    assert thinking == ""
    assert text == "Hello world"

    # 2. LangChain-style content blocks with thinking + text
    msg = MagicMock()
    msg.content = [
        {"type": "thinking", "thinking": "Step 1: check SEC-402."},
        {"type": "reasoning_content", "reasoning_content": {"reasoning_text": {"text": "Step 2: verify MFA."}}},
        {"type": "text", "text": "Hardware MFA is required."},
    ]
    thinking, text = extract_thinking_and_text(msg)
    assert "Step 1: check SEC-402." in thinking
    assert "Step 2: verify MFA." in thinking
    assert text == "Hardware MFA is required."


def test_rerank_documents_lexical_fallback():
    passages = [
        {"id": "p1", "content": "Annual leave is 24 days per year.", "rrf_score": 0.01},
        {"id": "p2", "content": "Production AWS requires FIDO2 hardware MFA under SEC-402.", "rrf_score": 0.02},
    ]
    with patch("app.core.bedrock.aws_client", side_effect=RuntimeError("Bedrock offline")):
        ranked = rerank_documents("AWS FIDO2 MFA SEC-402", passages, top_n=2)
    assert len(ranked) == 2
    assert ranked[0]["id"] == "p2"
    assert ranked[0]["score"] > ranked[1]["score"]


def test_model_router_schema_and_force_tier():
    forced = select_model_for_input("hi", force_tier="reasoning")
    assert isinstance(forced, DecisionRubric)
    assert forced.selected_model == "use_reasoning_model"
    assert 1 <= forced.complexity_score <= 10

    with patch("app.core.model_router.get_decision_llm", side_effect=RuntimeError("Offline")):
        rubric = select_model_for_input("Why did the deployment fail? Analyze root cause.")
        assert isinstance(rubric, DecisionRubric)
        assert rubric.selected_model == "use_reasoning_model"


def test_neo4j_label_formatting():
    label = format_tenant_project_label("acme-corp", "proj 01")
    assert label == "Tenant_acme_corp_Proj_proj_01"
