"""Dynamic Model Router using structured Pydantic DecisionRubric."""
from __future__ import annotations

import logging
from typing import Literal, Optional

from pydantic import BaseModel, Field

from app.core.bedrock import get_decision_llm

log = logging.getLogger("prodRag.router")

TierChoice = Literal["use_cheap_model", "use_complex_model", "use_reasoning_model"]


class DecisionRubric(BaseModel):
    selected_model: TierChoice = Field(
        description="Model tier to route the user request to based on complexity."
    )
    reasoning: str = Field(
        description="Concise justification for selecting this model tier."
    )
    complexity_score: int = Field(
        ge=1,
        le=10,
        description="Estimated task complexity from 1 (trivial lookup) to 10 (deep multi-step analysis).",
    )


_TIER_ALIASES = {
    "cheap": "use_cheap_model",
    "use_cheap_model": "use_cheap_model",
    "complex": "use_complex_model",
    "use_complex_model": "use_complex_model",
    "reasoning": "use_reasoning_model",
    "use_reasoning_model": "use_reasoning_model",
}


def select_model_for_input(
    user_input: str,
    force_tier: Optional[str] = None,
) -> DecisionRubric:
    """Route user input to the optimal Bedrock tier via structured output, with deterministic fallback."""
    if force_tier:
        normalized = _TIER_ALIASES.get(force_tier.strip().lower())
        if normalized:
            return DecisionRubric(
                selected_model=normalized,  # type: ignore[arg-type]
                reasoning=f"Explicitly forced to tier '{normalized}'.",
                complexity_score=8 if normalized == "use_reasoning_model" else 5,
            )

    prompt = (
        "Classify the complexity of the user's request and choose the right model tier:\n"
        "- use_cheap_model (1-3): simple factual lookups, greetings, single-policy definitions.\n"
        "- use_complex_model (4-7): multi-document synthesis, comparisons, summaries.\n"
        "- use_reasoning_model (8-10): deep multi-step analysis, root-cause debugging, trade-off evaluation.\n\n"
        f"User input: {user_input[:1200]}"
    )

    try:
        router_llm = get_decision_llm().with_structured_output(DecisionRubric)
        result = router_llm.invoke(prompt)
        if isinstance(result, DecisionRubric):
            return result
    except Exception as exc:
        log.debug("Decision LLM routing fallback (%s); using heuristic.", exc)

    q = user_input.lower()
    if any(k in q for k in ("analyze", "compare", "trade-off", "architecture", "why", "root cause", "evaluate")):
        return DecisionRubric(
            selected_model="use_reasoning_model",
            reasoning="Heuristic fallback: analytical/multi-step query detected.",
            complexity_score=8,
        )
    if len(user_input) > 140 or any(k in q for k in ("summarize", "explain", "across")):
        return DecisionRubric(
            selected_model="use_complex_model",
            reasoning="Heuristic fallback: multi-sentence synthesis query detected.",
            complexity_score=5,
        )
    return DecisionRubric(
        selected_model="use_cheap_model",
        reasoning="Heuristic fallback: concise lookup query detected.",
        complexity_score=2,
    )
