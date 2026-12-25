"""Unit tests for PromptBench zero-shot vs. few-shot benchmark comparison."""

from __future__ import annotations

import pytest

from promptbench.benchmark import compare_evaluations
from promptbench.evaluator import (
    LABEL_ORDER,
    CasePrediction,
    ClassMetrics,
    EvaluationResult,
    LatencyAndTokenStats,
)


def _make_eval_result(
    strategy: str,
    model: str = "llama-3.3-70b-versatile",
    accuracy: float = 0.8,
    macro_f1: float = 0.78,
    latency_ms: float = 120.0,
    cases_with_usage: int = 2,
    failed_predictions: int = 0,
    case_ids: tuple[str, str] = ("c1", "c2"),
) -> EvaluationResult:
    per_class = {
        lbl: ClassMetrics(lbl, 1, 0, 0, accuracy, accuracy, macro_f1, 1)
        for lbl in LABEL_ORDER
    }
    cases = [
        CasePrediction(
            case_id=case_ids[0],
            actual_label="legitimate",
            predicted_label="legitimate",
            confidence=0.9,
            reason="Ok",
            success=True,
            correct=True,
            model=model,
            latency_ms=latency_ms,
            prompt_tokens=20 if cases_with_usage else None,
            completion_tokens=10 if cases_with_usage else None,
            total_tokens=30 if cases_with_usage else None,
        ),
        CasePrediction(
            case_id=case_ids[1],
            actual_label="phishing",
            predicted_label=None if failed_predictions else "phishing",
            confidence=None if failed_predictions else 0.95,
            reason=None if failed_predictions else "Suspicious URL",
            success=failed_predictions == 0,
            correct=failed_predictions == 0,
            model=model,
            latency_ms=None if failed_predictions else latency_ms,
            error_category="rate_limit" if failed_predictions else None,
            error_message="Rate limit exceeded" if failed_predictions else None,
        ),
    ]
    return EvaluationResult(
        strategy=strategy,
        model=model,
        labels=LABEL_ORDER,
        total_cases=2,
        successful_predictions=2 - failed_predictions,
        failed_predictions=failed_predictions,
        failure_rate=failed_predictions / 2.0,
        accuracy=accuracy,
        per_class=per_class,
        macro_precision=accuracy,
        macro_recall=accuracy,
        macro_f1=macro_f1,
        weighted_precision=accuracy,
        weighted_recall=accuracy,
        weighted_f1=macro_f1,
        confusion_matrix=[[1, 0, 0], [0, 1 - failed_predictions, 0], [0, 0, 0]],
        stats=LatencyAndTokenStats(
            average_latency_ms=latency_ms,
            total_prompt_tokens=40 if cases_with_usage else 0,
            total_completion_tokens=20 if cases_with_usage else 0,
            total_tokens=60 if cases_with_usage else 0,
            cases_with_usage=cases_with_usage,
        ),
        cases=cases,
    )


def test_compare_evaluations_computes_metric_and_failure_deltas() -> None:
    zs = _make_eval_result("zero_shot", accuracy=0.5, macro_f1=0.5, latency_ms=100.0, failed_predictions=1)
    fs = _make_eval_result("few_shot", accuracy=1.0, macro_f1=1.0, latency_ms=150.0, failed_predictions=0)

    comp = compare_evaluations(zs, fs, dataset_name="sample_cases", reference_dataset_size=15)
    assert comp.deltas["accuracy"].difference == pytest.approx(0.5)
    assert comp.deltas["macro_f1"].difference == pytest.approx(0.5)
    assert comp.deltas["average_latency_ms"].difference == pytest.approx(50.0)
    assert comp.deltas["failure_rate"].difference == pytest.approx(-0.5)
    assert comp.metadata.eval_dataset_size == 2
    assert comp.metadata.reference_dataset_size == 15


def test_compare_evaluations_rejects_mismatched_datasets_or_models() -> None:
    zs = _make_eval_result("zero_shot", case_ids=("c1", "c2"))
    fs_diff_data = _make_eval_result("few_shot", case_ids=("c1", "c99"))
    with pytest.raises(ValueError, match="different evaluation datasets"):
        compare_evaluations(zs, fs_diff_data)

    fs_diff_model = _make_eval_result("few_shot", model="llama-3.1-8b-instant")
    with pytest.raises(ValueError, match="Incompatible models"):
        compare_evaluations(zs, fs_diff_model)


def test_compare_evaluations_handles_missing_token_usage_safely() -> None:
    zs = _make_eval_result("zero_shot", cases_with_usage=0)
    fs = _make_eval_result("few_shot", cases_with_usage=0)

    comp = compare_evaluations(zs, fs)
    assert comp.deltas["total_tokens"].difference is None
    assert comp.deltas["estimated_total_usd"].difference is None
    assert comp.zero_shot_cost.available is False
