"""4-Tier AWS Bedrock Factory, Embeddings, Reranking, and Thinking Block Extractor."""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import boto3
from langchain_aws import BedrockEmbeddings, ChatBedrockConverse

from app.aws import client as aws_client
from app.config import settings

log = logging.getLogger("prodRag.bedrock")

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "has", "have", "how", "i", "in", "is", "it", "its", "of",
    "on", "or", "that", "the", "their", "this", "to", "was", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your",
}


def _tokenize(text: str) -> List[str]:
    return [
        w for w in re.findall(r"[a-z0-9_-]+", text.lower())
        if len(w) > 1 and w not in STOP_WORDS
    ]


def get_decision_llm() -> ChatBedrockConverse:
    """Fast, deterministic routing & classification LLM (Nova Lite)."""
    s = settings()
    return ChatBedrockConverse(
        model=s.bedrock_decision_model,
        region_name=s.aws_region,
        client=aws_client("bedrock-runtime"),
        temperature=0.0,
        max_tokens=512,
    )


def get_cheap_llm() -> ChatBedrockConverse:
    """Low-cost, high-speed synthesis LLM (Claude Haiku 4.5)."""
    s = settings()
    return ChatBedrockConverse(
        model=s.bedrock_cheap_model,
        region_name=s.aws_region,
        client=aws_client("bedrock-runtime"),
        temperature=0.1,
        max_tokens=1500,
    )


def get_complex_llm() -> ChatBedrockConverse:
    """High-capability synthesis LLM (Claude Sonnet 4.6)."""
    s = settings()
    return ChatBedrockConverse(
        model=s.bedrock_complex_model,
        region_name=s.aws_region,
        client=aws_client("bedrock-runtime"),
        temperature=0.1,
        max_tokens=2048,
    )


def get_reasoning_llm() -> ChatBedrockConverse:
    """Deep reasoning LLM with Extended Thinking enabled (Claude Sonnet 4.6)."""
    s = settings()
    return ChatBedrockConverse(
        model=s.bedrock_reasoning_model,
        region_name=s.aws_region,
        client=aws_client("bedrock-runtime"),
        temperature=1.0,
        max_tokens=4096,
        additional_model_request_fields={
            "thinking": {"type": "enabled", "budget_tokens": s.reasoning_budget_tokens}
        },
    )


def get_vision_llm() -> ChatBedrockConverse:
    """Multimodal vision LLM for images, charts, and diagrams (Claude Sonnet 4.6)."""
    s = settings()
    return ChatBedrockConverse(
        model=s.bedrock_vision_model,
        region_name=s.aws_region,
        client=aws_client("bedrock-runtime"),
        temperature=0.1,
        max_tokens=1500,
    )


def get_embeddings() -> BedrockEmbeddings:
    """Amazon Titan Text Embeddings V2 (1024-dim)."""
    s = settings()
    return BedrockEmbeddings(
        model_id=s.bedrock_embed_model,
        region_name=s.aws_region,
        client=aws_client("bedrock-runtime"),
    )


def extract_thinking_and_text(chunk: Any) -> Tuple[str, str]:
    """Separate Claude's `reasoning_content` / `thinking` blocks from visible response text.

    Supports LangChain AIMessage / AIMessageChunk, raw Bedrock content lists, dicts, or plain strings.
    Returns `(thinking, text)`.
    """
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return "", content

    thinking_parts: List[str] = []
    text_parts: List[str] = []

    if isinstance(content, dict):
        content = [content]

    if isinstance(content, list):
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, dict):
                continue

            btype = block.get("type", "")
            if btype in ("thinking", "reasoning_content") or "reasoningContent" in block or "thinking" in block:
                if "thinking" in block and isinstance(block["thinking"], str):
                    thinking_parts.append(block["thinking"])
                elif "reasoning_content" in block and isinstance(block["reasoning_content"], dict):
                    rt = block["reasoning_content"].get("reasoning_text", {})
                    if isinstance(rt, dict) and rt.get("text"):
                        thinking_parts.append(rt["text"])
                elif "reasoningContent" in block and isinstance(block["reasoningContent"], dict):
                    rt = block["reasoningContent"].get("reasoningText", {})
                    if isinstance(rt, dict) and rt.get("text"):
                        thinking_parts.append(rt["text"])
                elif block.get("text"):
                    thinking_parts.append(str(block["text"]))
            elif btype == "text" or "text" in block:
                text_parts.append(str(block.get("text", "")))

    return "\n".join(p for p in thinking_parts if p), "".join(text_parts)


def rerank_documents(query: str, passages: List[Dict[str, Any]], top_n: Optional[int] = None) -> List[Dict[str, Any]]:
    """Rerank passages via Amazon Bedrock `cohere.rerank-v3-5:0` with pure-Python lexical overlap fallback."""
    if not passages:
        return []
    s = settings()
    limit = top_n if top_n is not None else s.rerank_top_n

    try:
        try:
            rt_client = aws_client("bedrock-agent-runtime")
        except Exception:
            rt_client = boto3.client("bedrock-agent-runtime", region_name=s.aws_region)

        resp = rt_client.rerank(
            queries=[{"type": "TEXT", "textQuery": {"text": query}}],
            sources=[
                {
                    "type": "INLINE",
                    "inlineDocumentSource": {
                        "type": "TEXT",
                        "textDocument": {
                            "text": (
                                p.get("content")
                                or p.get("metadata", {}).get("text", "")
                            )[:4000]
                        },
                    },
                }
                for p in passages
            ],
            rerankingConfiguration={
                "type": "BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration": {
                    "numberOfResults": min(limit, len(passages)),
                    "rerankingModelConfiguration": {
                        "modelArn": f"arn:aws:bedrock:{s.aws_region}::foundation-model/{s.bedrock_rerank_model}"
                    },
                },
            },
        )
        ranked = []
        for r in resp.get("results", []):
            item = dict(passages[r["index"]])
            item["score"] = float(r["relevanceScore"])
            ranked.append(item)
        return ranked
    except Exception as exc:
        log.debug("Bedrock rerank unavailable (%s); using lexical overlap fallback.", exc)
        q_tokens = set(_tokenize(query))
        scored = []
        for p in passages:
            item = dict(p)
            text = item.get("content") or item.get("metadata", {}).get("text", "")
            d_tokens = set(_tokenize(text))
            overlap = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
            rrf_bonus = min(float(item.get("rrf_score", 0.0)) * 5.0, 0.25)
            item["score"] = round(min(overlap + rrf_bonus, 1.0), 4)
            scored.append(item)
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:limit]
