"""Configurable API cost estimation for PromptBench.

All pricing values are reference estimates in USD per 1 million tokens.
They are intentionally isolated here so users can update rates from
Groq's published pricing page without touching evaluation logic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from promptbench.evaluator import EvaluationResult


@dataclass(frozen=True)
class ModelPricing:
    """Estimated API pricing for a model in USD per 1,000,000 tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float
    source_note: str = "Configurable reference rate; verify against Groq pricing."

    def __post_init__(self) -> None:
        if self.input_per_1m_usd < 0 or self.output_per_1m_usd < 0:
            raise ValueError("Model pricing rates must be non-negative.")


# Reference rates in USD per 1M tokens (estimates only, not exact billing rates).
DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    "llama-3.3-70b-versatile": ModelPricing(
        input_per_1m_usd=0.59,
        output_per_1m_usd=0.79,
        source_note="Reference Groq rate (USD per 1M tokens); update as needed.",
    ),
    "llama-3.1-8b-instant": ModelPricing(
        input_per_1m_usd=0.05,
        output_per_1m_usd=0.08,
        source_note="Reference Groq rate (USD per 1M tokens); update as needed.",
    ),
    "mixtral-8x7b-32768": ModelPricing(
        input_per_1m_usd=0.24,
        output_per_1m_usd=0.24,
        source_note="Reference Groq rate (USD per 1M tokens); update as needed.",
    ),
}


@dataclass(frozen=True)
class CostEstimate:
    """Estimated API cost derived from reported token usage."""

    model: str
    available: bool
    estimated_input_usd: float | None
    estimated_output_usd: float | None
    estimated_total_usd: float | None
    pricing_unit: str = "USD per 1M tokens"
    status: str = "estimated"
    note: str = ""


def estimate_cost_from_tokens(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    pricing_table: Mapping[str, ModelPricing] | None = None,
) -> CostEstimate:
    """Estimate input, output, and total USD cost from token counts.

    Returns ``available=False`` without inventing numbers if token counts are
    missing or if ``model`` has no configured pricing entry.
    """
    table = pricing_table if pricing_table is not None else DEFAULT_MODEL_PRICING
    cleaned_model = model.strip()

    if cleaned_model not in table:
        return CostEstimate(
            model=cleaned_model,
            available=False,
            estimated_input_usd=None,
            estimated_output_usd=None,
            estimated_total_usd=None,
            status="unknown_model_pricing",
            note=f"No pricing configured for model '{cleaned_model}'.",
        )

    if prompt_tokens is None or completion_tokens is None:
        return CostEstimate(
            model=cleaned_model,
            available=False,
            estimated_input_usd=None,
            estimated_output_usd=None,
            estimated_total_usd=None,
            status="missing_token_usage",
            note="Token usage was not reported by the API; cost cannot be estimated.",
        )

    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    pricing = table[cleaned_model]
    input_cost = round((prompt_tokens / 1_000_000.0) * pricing.input_per_1m_usd, 8)
    output_cost = round((completion_tokens / 1_000_000.0) * pricing.output_per_1m_usd, 8)
    total_cost = round(input_cost + output_cost, 8)

    return CostEstimate(
        model=cleaned_model,
        available=True,
        estimated_input_usd=input_cost,
        estimated_output_usd=output_cost,
        estimated_total_usd=total_cost,
        status="estimated",
        note="Estimated cost based on reported token usage; not an exact billing amount.",
    )


def estimate_evaluation_cost(
    result: EvaluationResult,
    pricing_table: Mapping[str, ModelPricing] | None = None,
) -> CostEstimate:
    """Estimate API cost for an ``EvaluationResult`` when usage metadata exists."""
    if result.stats.cases_with_usage == 0:
        return estimate_cost_from_tokens(
            model=result.model,
            prompt_tokens=None,
            completion_tokens=None,
            pricing_table=pricing_table,
        )

    return estimate_cost_from_tokens(
        model=result.model,
        prompt_tokens=result.stats.total_prompt_tokens,
        completion_tokens=result.stats.total_completion_tokens,
        pricing_table=pricing_table,
    )
