"""Zero-shot vs. few-shot benchmark comparison for PromptBench."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from promptbench.cost import CostEstimate, ModelPricing, estimate_evaluation_cost
from promptbench.evaluator import EvaluationResult


@dataclass(frozen=True)
class MetricDelta:
    """Side-by-side comparison of one metric (``difference = few_shot - zero_shot``)."""

    zero_shot: float | int | None
    few_shot: float | int | None
    difference: float | int | None


@dataclass(frozen=True)
class BenchmarkMetadata:
    """Reproducibility metadata captured alongside a benchmark comparison."""

    timestamp_utc: str
    dataset_name: str
    eval_dataset_size: int
    reference_dataset_size: int | None
    few_shot_n_examples: int
    model: str


@dataclass(frozen=True)
class BenchmarkComparison:
    """Structured comparison between zero-shot and few-shot evaluation results."""

    metadata: BenchmarkMetadata
    zero_shot: EvaluationResult
    few_shot: EvaluationResult
    zero_shot_cost: CostEstimate
    few_shot_cost: CostEstimate
    deltas: dict[str, MetricDelta]


def _make_delta(zs_val: float | int | None, fs_val: float | int | None) -> MetricDelta:
    if zs_val is None or fs_val is None:
        return MetricDelta(zero_shot=zs_val, few_shot=fs_val, difference=None)
    if isinstance(zs_val, int) and isinstance(fs_val, int):
        return MetricDelta(zero_shot=zs_val, few_shot=fs_val, difference=fs_val - zs_val)
    return MetricDelta(
        zero_shot=zs_val,
        few_shot=fs_val,
        difference=round(float(fs_val) - float(zs_val), 8),
    )


def compare_evaluations(
    zero_shot_result: EvaluationResult,
    few_shot_result: EvaluationResult,
    dataset_name: str = "sample_cases",
    reference_dataset_size: int | None = None,
    few_shot_n_examples: int = 3,
    pricing_table: Mapping[str, ModelPricing] | None = None,
    timestamp_utc: str | None = None,
) -> BenchmarkComparison:
    """Compare zero-shot and few-shot ``EvaluationResult`` objects without rerunning APIs."""
    if zero_shot_result.strategy != "zero_shot":
        raise ValueError("zero_shot_result must have strategy='zero_shot'.")
    if few_shot_result.strategy != "few_shot":
        raise ValueError("few_shot_result must have strategy='few_shot'.")

    if zero_shot_result.model != few_shot_result.model:
        raise ValueError(
            f"Incompatible models for comparison: {zero_shot_result.model!r} vs "
            f"{few_shot_result.model!r}."
        )

    zs_sig = [(c.case_id, c.actual_label) for c in zero_shot_result.cases]
    fs_sig = [(c.case_id, c.actual_label) for c in few_shot_result.cases]
    if zero_shot_result.total_cases != few_shot_result.total_cases or zs_sig != fs_sig:
        raise ValueError(
            "Cannot compare results evaluated on different evaluation datasets."
        )

    zs_cost = estimate_evaluation_cost(zero_shot_result, pricing_table=pricing_table)
    fs_cost = estimate_evaluation_cost(few_shot_result, pricing_table=pricing_table)

    zs_tokens = (
        zero_shot_result.stats.total_tokens
        if zero_shot_result.stats.cases_with_usage > 0
        else None
    )
    fs_tokens = (
        few_shot_result.stats.total_tokens
        if few_shot_result.stats.cases_with_usage > 0
        else None
    )

    zs_latency = (
        zero_shot_result.stats.average_latency_ms
        if zero_shot_result.successful_predictions > 0
        else None
    )
    fs_latency = (
        few_shot_result.stats.average_latency_ms
        if few_shot_result.successful_predictions > 0
        else None
    )

    deltas = {
        "accuracy": _make_delta(zero_shot_result.accuracy, few_shot_result.accuracy),
        "macro_precision": _make_delta(
            zero_shot_result.macro_precision, few_shot_result.macro_precision
        ),
        "macro_recall": _make_delta(
            zero_shot_result.macro_recall, few_shot_result.macro_recall
        ),
        "macro_f1": _make_delta(zero_shot_result.macro_f1, few_shot_result.macro_f1),
        "weighted_f1": _make_delta(zero_shot_result.weighted_f1, few_shot_result.weighted_f1),
        "average_latency_ms": _make_delta(zs_latency, fs_latency),
        "total_tokens": _make_delta(zs_tokens, fs_tokens),
        "failure_rate": _make_delta(zero_shot_result.failure_rate, few_shot_result.failure_rate),
        "estimated_total_usd": _make_delta(
            zs_cost.estimated_total_usd, fs_cost.estimated_total_usd
        ),
    }

    resolved_ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    metadata = BenchmarkMetadata(
        timestamp_utc=resolved_ts,
        dataset_name=dataset_name.strip() or "unknown_dataset",
        eval_dataset_size=zero_shot_result.total_cases,
        reference_dataset_size=reference_dataset_size,
        few_shot_n_examples=few_shot_n_examples,
        model=zero_shot_result.model,
    )

    return BenchmarkComparison(
        metadata=metadata,
        zero_shot=zero_shot_result,
        few_shot=few_shot_result,
        zero_shot_cost=zs_cost,
        few_shot_cost=fs_cost,
        deltas=deltas,
    )
