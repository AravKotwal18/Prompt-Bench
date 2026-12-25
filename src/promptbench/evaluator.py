"""Batch evaluation engine and classification metrics for PromptBench."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from promptbench.dataset import REQUIRED_COLUMNS, VALID_LABELS, DatasetValidationError
from promptbench.groq_client import (
    GroqAuthError,
    GroqClient,
    GroqClientError,
    GroqNetworkError,
    GroqRateLimitError,
    GroqResponseError,
    _sanitize_error_message,
)
from promptbench.prompts import PROMPT_STRATEGIES, classify_case
from promptbench.response_parser import ResponseParseError, ResponseValidationError

LABEL_ORDER: tuple[str, ...] = ("legitimate", "phishing", "refund_request")


@dataclass(frozen=True)
class CasePrediction:
    """Per-case evaluation outcome (either a validated prediction or a recorded failure)."""

    case_id: str
    actual_label: str
    predicted_label: str | None
    confidence: float | None
    reason: str | None
    success: bool
    correct: bool
    model: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    error_category: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class ClassMetrics:
    """One-vs-rest classification metrics for a single label."""

    label: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    support: int


@dataclass(frozen=True)
class LatencyAndTokenStats:
    """Aggregate latency and token usage across successful classification calls."""

    average_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    cases_with_usage: int


@dataclass(frozen=True)
class EvaluationResult:
    """Complete aggregate and per-case evaluation summary."""

    strategy: str
    model: str
    labels: tuple[str, ...]
    total_cases: int
    successful_predictions: int
    failed_predictions: int
    failure_rate: float
    accuracy: float
    per_class: dict[str, ClassMetrics]
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    confusion_matrix: list[list[int]]
    stats: LatencyAndTokenStats
    cases: list[CasePrediction]


def _safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else 0.0


def _validate_dataframe(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if df.empty:
        raise DatasetValidationError(f"{name} must not be empty.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"{name} is missing required column(s): {', '.join(missing_cols)}"
        )

    cleaned = df.copy()
    for col in REQUIRED_COLUMNS:
        if cleaned[col].isna().any():
            raise DatasetValidationError(f"{name} column '{col}' contains missing values.")
        cleaned[col] = cleaned[col].astype(str).str.strip()
        if (cleaned[col] == "").any():
            raise DatasetValidationError(f"{name} column '{col}' contains blank values.")

    if cleaned["id"].duplicated().any():
        dupes = sorted(cleaned.loc[cleaned["id"].duplicated(), "id"].unique().tolist())
        raise DatasetValidationError(
            f"{name} contains duplicate id value(s): {', '.join(dupes)}"
        )

    invalid_labels = sorted(set(cleaned["label"].unique()) - VALID_LABELS)
    if invalid_labels:
        raise DatasetValidationError(
            f"{name} contains invalid label(s): {', '.join(invalid_labels)}"
        )

    return cleaned.reset_index(drop=True)


def compute_confusion_matrix(
    actuals: Sequence[str],
    predictions: Sequence[str],
    labels: tuple[str, ...] = LABEL_ORDER,
) -> list[list[int]]:
    """Build an N x N confusion matrix where rows are actuals and columns are predictions."""
    if len(actuals) != len(predictions):
        raise ValueError("actuals and predictions must have the same length.")

    index_by_label = {label: idx for idx, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]

    for actual, pred in zip(actuals, predictions):
        if actual not in index_by_label:
            raise ValueError(f"Unknown actual label: {actual!r}")
        if pred not in index_by_label:
            raise ValueError(f"Unknown predicted label: {pred!r}")
        matrix[index_by_label[actual]][index_by_label[pred]] += 1

    return matrix


def compute_classification_metrics(
    actuals: Sequence[str],
    predictions: Sequence[str],
    labels: tuple[str, ...] = LABEL_ORDER,
) -> dict[str, Any]:
    """Compute accuracy, per-class P/R/F1, macro/weighted averages, and confusion matrix.

    Averaging convention:
    - Macro average is the unweighted arithmetic mean across all three fixed classes
      (including any class with zero support, whose precision/recall/F1 is 0.0).
    - Weighted average weights each class metric by its actual support among
      successful predictions.
    """
    matrix = compute_confusion_matrix(actuals, predictions, labels=labels)
    total = len(actuals)
    correct_total = sum(matrix[i][i] for i in range(len(labels)))
    accuracy = _safe_divide(correct_total, total)

    per_class: dict[str, ClassMetrics] = {}
    for idx, label in enumerate(labels):
        tp = matrix[idx][idx]
        fp = sum(matrix[r][idx] for r in range(len(labels)) if r != idx)
        fn = sum(matrix[idx][c] for c in range(len(labels)) if c != idx)
        support = tp + fn
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = _safe_divide(2.0 * precision * recall, precision + recall)
        per_class[label] = ClassMetrics(
            label=label,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            support=support,
        )

    num_classes = len(labels)
    macro_precision = sum(m.precision for m in per_class.values()) / num_classes
    macro_recall = sum(m.recall for m in per_class.values()) / num_classes
    macro_f1 = sum(m.f1 for m in per_class.values()) / num_classes

    total_support = sum(m.support for m in per_class.values())
    weighted_precision = _safe_divide(
        sum(m.precision * m.support for m in per_class.values()), total_support
    )
    weighted_recall = _safe_divide(
        sum(m.recall * m.support for m in per_class.values()), total_support
    )
    weighted_f1 = _safe_divide(
        sum(m.f1 * m.support for m in per_class.values()), total_support
    )

    return {
        "accuracy": accuracy,
        "per_class": per_class,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "confusion_matrix": matrix,
    }


def _classify_exception_category(exc: Exception) -> str:
    if isinstance(exc, GroqAuthError):
        return "auth_error"
    if isinstance(exc, GroqRateLimitError):
        return "rate_limit"
    if isinstance(exc, GroqNetworkError):
        return "network_error"
    if isinstance(exc, GroqResponseError):
        return "groq_response_error"
    if isinstance(exc, GroqClientError):
        return "api_error"
    if isinstance(exc, ResponseParseError):
        return "parse_error"
    if isinstance(exc, ResponseValidationError):
        return "validation_error"
    return "unexpected_error"


def evaluate_dataset(
    eval_df: pd.DataFrame,
    client: GroqClient,
    strategy: str = "zero_shot",
    reference_df: pd.DataFrame | None = None,
    n_examples: int = 3,
    model: str | None = None,
) -> EvaluationResult:
    """Evaluate a labeled dataset using ``classify_case()`` and compute metrics.

    When ``strategy == 'few_shot'``, ``reference_df`` must be provided as a
    separate dataset with no overlapping IDs against ``eval_df``.
    """
    if strategy not in PROMPT_STRATEGIES:
        allowed = ", ".join(sorted(PROMPT_STRATEGIES))
        raise ValueError(f"Unknown strategy {strategy!r}. Allowed: {allowed}")

    validated_eval = _validate_dataframe(eval_df, "eval_df")
    validated_ref: pd.DataFrame | None = None

    if strategy == "few_shot":
        if reference_df is None:
            raise ValueError(
                "reference_df must be provided separately when strategy='few_shot'."
            )
        validated_ref = _validate_dataframe(reference_df, "reference_df")
        overlap = sorted(set(validated_eval["id"]) & set(validated_ref["id"]))
        if overlap:
            raise DatasetValidationError(
                "eval_df and reference_df must not share overlapping IDs: "
                f"{', '.join(overlap)}"
            )
        if len(validated_ref) < n_examples:
            raise ValueError(
                f"reference_df has {len(validated_ref)} rows, fewer than n_examples={n_examples}."
            )

    resolved_model = (model or client.config.model).strip()
    case_results: list[CasePrediction] = []
    successful_actuals: list[str] = []
    successful_preds: list[str] = []
    latencies: list[float] = []
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    cases_with_usage = 0

    for row in validated_eval.to_dict(orient="records"):
        case_id = str(row["id"])
        case_text = str(row["text"])
        actual_label = str(row["label"])

        try:
            outcome = classify_case(
                case_text=case_text,
                client=client,
                strategy=strategy,
                examples=validated_ref,
                n_examples=n_examples,
                exclude_id=case_id,
                model=resolved_model,
            )
            usage = outcome.token_usage
            prompt_tok = usage.prompt_tokens if usage else None
            comp_tok = usage.completion_tokens if usage else None
            tot_tok = usage.total_tokens if usage else None

            if usage is not None:
                cases_with_usage += 1
                total_prompt_tokens += prompt_tok or 0
                total_completion_tokens += comp_tok or 0
                total_tokens += tot_tok or 0

            latencies.append(outcome.latency_ms)
            successful_actuals.append(actual_label)
            successful_preds.append(outcome.label)

            case_results.append(
                CasePrediction(
                    case_id=case_id,
                    actual_label=actual_label,
                    predicted_label=outcome.label,
                    confidence=outcome.confidence,
                    reason=outcome.reason,
                    success=True,
                    correct=(outcome.label == actual_label),
                    model=outcome.model,
                    latency_ms=outcome.latency_ms,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    total_tokens=tot_tok,
                )
            )
        except Exception as exc:
            case_results.append(
                CasePrediction(
                    case_id=case_id,
                    actual_label=actual_label,
                    predicted_label=None,
                    confidence=None,
                    reason=None,
                    success=False,
                    correct=False,
                    model=resolved_model,
                    error_category=_classify_exception_category(exc),
                    error_message=_sanitize_error_message(exc, client.config.api_key),
                )
            )

    total_cases = len(case_results)
    successful_count = len(successful_actuals)
    failed_count = total_cases - successful_count
    failure_rate = _safe_divide(failed_count, total_cases)

    metrics = compute_classification_metrics(
        successful_actuals,
        successful_preds,
        labels=LABEL_ORDER,
    )
    avg_latency = _safe_divide(sum(latencies), len(latencies))

    return EvaluationResult(
        strategy=strategy,
        model=resolved_model,
        labels=LABEL_ORDER,
        total_cases=total_cases,
        successful_predictions=successful_count,
        failed_predictions=failed_count,
        failure_rate=failure_rate,
        accuracy=metrics["accuracy"],
        per_class=metrics["per_class"],
        macro_precision=metrics["macro_precision"],
        macro_recall=metrics["macro_recall"],
        macro_f1=metrics["macro_f1"],
        weighted_precision=metrics["weighted_precision"],
        weighted_recall=metrics["weighted_recall"],
        weighted_f1=metrics["weighted_f1"],
        confusion_matrix=metrics["confusion_matrix"],
        stats=LatencyAndTokenStats(
            average_latency_ms=round(avg_latency, 2),
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_tokens=total_tokens,
            cases_with_usage=cases_with_usage,
        ),
        cases=case_results,
    )
