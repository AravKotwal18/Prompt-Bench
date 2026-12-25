"""Unit tests for PromptBench API cost estimation."""

from __future__ import annotations

import pytest

from promptbench.config import DEFAULT_GROQ_MODEL
from promptbench.cost import (
    DEFAULT_MODEL_PRICING,
    ModelPricing,
    estimate_cost_from_tokens,
    estimate_evaluation_cost,
)
from promptbench.evaluator import (
    LABEL_ORDER,
    ClassMetrics,
    EvaluationResult,
    LatencyAndTokenStats,
)


def _dummy_eval_result(
    model: str = "llama-3.3-70b-versatile",
    prompt_tokens: int = 1000,
    completion_tokens: int = 500,
    cases_with_usage: int = 2,
) -> EvaluationResult:
    per_class = {
        lbl: ClassMetrics(lbl, 1, 0, 0, 1.0, 1.0, 1.0, 1) for lbl in LABEL_ORDER
    }
    return EvaluationResult(
        strategy="zero_shot",
        model=model,
        labels=LABEL_ORDER,
        total_cases=2,
        successful_predictions=2,
        failed_predictions=0,
        failure_rate=0.0,
        accuracy=1.0,
        per_class=per_class,
        macro_precision=1.0,
        macro_recall=1.0,
        macro_f1=1.0,
        weighted_precision=1.0,
        weighted_recall=1.0,
        weighted_f1=1.0,
        confusion_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 0]],
        stats=LatencyAndTokenStats(
            average_latency_ms=100.0,
            total_prompt_tokens=prompt_tokens,
            total_completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cases_with_usage=cases_with_usage,
        ),
        cases=[],
    )


def test_estimate_cost_computes_input_output_and_total() -> None:
    # llama-3.3-70b-versatile: 0.59 / 1M input, 0.79 / 1M output
    est = estimate_cost_from_tokens(
        model="llama-3.3-70b-versatile",
        prompt_tokens=1_000_000,
        completion_tokens=500_000,
    )
    assert est.available is True
    assert est.status == "estimated"
    assert est.estimated_input_usd == pytest.approx(0.59)
    assert est.estimated_output_usd == pytest.approx(0.395)
    assert est.estimated_total_usd == pytest.approx(0.985)


def test_estimate_cost_supports_multiple_models_and_zero_tokens() -> None:
    custom = {
        "model-a": ModelPricing(input_per_1m_usd=1.0, output_per_1m_usd=2.0),
        "model-b": ModelPricing(input_per_1m_usd=0.1, output_per_1m_usd=0.2),
    }
    est_a = estimate_cost_from_tokens("model-a", 100_000, 50_000, pricing_table=custom)
    est_b = estimate_cost_from_tokens("model-b", 100_000, 50_000, pricing_table=custom)
    est_zero = estimate_cost_from_tokens("model-a", 0, 0, pricing_table=custom)

    assert est_a.estimated_total_usd == pytest.approx(0.2)
    assert est_b.estimated_total_usd == pytest.approx(0.02)
    assert est_zero.available is True
    assert est_zero.estimated_total_usd == 0.0


def test_estimate_cost_handles_missing_usage_and_unknown_model() -> None:
    missing = estimate_evaluation_cost(_dummy_eval_result(cases_with_usage=0))
    assert missing.available is False
    assert missing.status == "missing_token_usage"
    assert missing.estimated_total_usd is None

    unknown = estimate_evaluation_cost(_dummy_eval_result(model="unknown-open-model"))
    assert unknown.available is False
    assert unknown.status == "unknown_model_pricing"
    assert unknown.estimated_total_usd is None


def test_default_groq_model_has_explicit_unverified_provenance_note() -> None:
    assert DEFAULT_GROQ_MODEL in DEFAULT_MODEL_PRICING
    note = DEFAULT_MODEL_PRICING[DEFAULT_GROQ_MODEL].source_note.lower()
    assert "unverified" in note
    assert "https://groq.com/pricing" in note
