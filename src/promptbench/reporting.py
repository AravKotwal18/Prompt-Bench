"""Markdown and CSV report exporters for PromptBench."""

from __future__ import annotations

import csv
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from promptbench.benchmark import BenchmarkComparison
from promptbench.cost import CostEstimate
from promptbench.evaluator import EvaluationResult


def _format_cost(cost: CostEstimate) -> str:
    if not cost.available or cost.estimated_total_usd is None:
        return f"Unavailable ({cost.status})"
    return (
        f"${cost.estimated_total_usd:.6f} USD (estimated: "
        f"input=${cost.estimated_input_usd:.6f}, output=${cost.estimated_output_usd:.6f})"
    )


def _format_confusion_matrix_md(result: EvaluationResult) -> list[str]:
    labels = list(result.labels)
    lines = [
        f"### {result.strategy} Confusion Matrix (Rows = Actual, Columns = Predicted)",
        "",
        "| Actual \\ Predicted | " + " | ".join(labels) + " |",
        "| :--- | " + " | ".join("---:" for _ in labels) + " |",
    ]
    for label, row in zip(labels, result.confusion_matrix):
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    lines.append("")
    return lines


def _build_markdown_report(
    comparison: BenchmarkComparison,
    reports_dir: Path,
    chart_paths: Mapping[str, Path] | None = None,
) -> str:
    meta = comparison.metadata
    zs = comparison.zero_shot
    fs = comparison.few_shot

    lines: list[str] = [
        "# PromptBench Benchmark Report",
        "",
        "## Run Metadata",
        f"- **Timestamp (UTC):** `{meta.timestamp_utc}`",
        f"- **Model:** `{meta.model}`",
        f"- **Evaluation Dataset:** `{meta.dataset_name}` ({meta.eval_dataset_size} cases)",
        f"- **Reference Dataset Size (Few-Shot):** {meta.reference_dataset_size if meta.reference_dataset_size is not None else 'N/A'}",
        f"- **Few-Shot Example Count:** {meta.few_shot_n_examples}",
        "",
        "## Strategy Comparison",
        "",
        "| Metric | Zero-Shot | Few-Shot | Difference (Few-Shot - Zero-Shot) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Successful Predictions | {zs.successful_predictions}/{zs.total_cases} | {fs.successful_predictions}/{fs.total_cases} | — |",
        f"| Failed Predictions | {zs.failed_predictions} ({zs.failure_rate:.1%}) | {fs.failed_predictions} ({fs.failure_rate:.1%}) | {comparison.deltas['failure_rate'].difference:+.4f} |",
        f"| Accuracy | {zs.accuracy:.4f} | {fs.accuracy:.4f} | {comparison.deltas['accuracy'].difference:+.4f} |",
        f"| Macro Precision | {zs.macro_precision:.4f} | {fs.macro_precision:.4f} | {comparison.deltas['macro_precision'].difference:+.4f} |",
        f"| Macro Recall | {zs.macro_recall:.4f} | {fs.macro_recall:.4f} | {comparison.deltas['macro_recall'].difference:+.4f} |",
        f"| Macro F1 | {zs.macro_f1:.4f} | {fs.macro_f1:.4f} | {comparison.deltas['macro_f1'].difference:+.4f} |",
        f"| Weighted F1 | {zs.weighted_f1:.4f} | {fs.weighted_f1:.4f} | {comparison.deltas['weighted_f1'].difference:+.4f} |",
        f"| Average Latency (ms) | {zs.stats.average_latency_ms:.2f} | {fs.stats.average_latency_ms:.2f} | {comparison.deltas['average_latency_ms'].difference if comparison.deltas['average_latency_ms'].difference is not None else 'N/A'} |",
        f"| Total Tokens | {zs.stats.total_tokens if zs.stats.cases_with_usage else 'N/A'} | {fs.stats.total_tokens if fs.stats.cases_with_usage else 'N/A'} | {comparison.deltas['total_tokens'].difference if comparison.deltas['total_tokens'].difference is not None else 'N/A'} |",
        "",
        "## Estimated API Cost (Reference Estimates Only)",
        f"- **Zero-Shot:** {_format_cost(comparison.zero_shot_cost)}",
        f"- **Few-Shot:** {_format_cost(comparison.few_shot_cost)}",
        "",
        "## Per-Class Metrics",
        "",
        "| Strategy | Label | Precision | Recall | F1 | Support |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]

    for res in (zs, fs):
        for label in res.labels:
            cm = res.per_class[label]
            lines.append(
                f"| {res.strategy} | {label} | {cm.precision:.4f} | {cm.recall:.4f} | {cm.f1:.4f} | {cm.support} |"
            )

    lines.append("")
    lines.extend(_format_confusion_matrix_md(zs))
    lines.extend(_format_confusion_matrix_md(fs))

    if chart_paths:
        lines.append("## Figures")
        resolved_reports_dir = reports_dir.resolve()
        for key, path in chart_paths.items():
            rel_path = os.path.relpath(path.resolve(), start=resolved_reports_dir).replace(
                "\\", "/"
            )
            lines.append(f"### {key}")
            lines.append(f"![{key}]({rel_path})")
            lines.append("")

    lines.extend(
        [
            "## Limitations & Caveats",
            "- Evaluation uses synthetic financial-support and phishing examples; results do not represent production traffic.",
            "- Classification metrics are calculated strictly over successful predictions; failed API/parse cases are reported separately.",
            "- Estimated API costs are derived from configurable reference rates (USD per 1M tokens) and are not exact billing invoices.",
            "- Results from different evaluation datasets are not directly comparable.",
            "",
        ]
    )
    return "\n".join(lines)


def _export_case_predictions_csv(comparison: BenchmarkComparison, out_path: Path) -> Path:
    fieldnames = [
        "case_id",
        "strategy",
        "actual_label",
        "predicted_label",
        "success",
        "correct",
        "confidence",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "error_category",
        "error_message",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for result in (comparison.zero_shot, comparison.few_shot):
            for case in result.cases:
                writer.writerow(
                    {
                        "case_id": case.case_id,
                        "strategy": result.strategy,
                        "actual_label": case.actual_label,
                        "predicted_label": case.predicted_label if case.predicted_label is not None else "",
                        "success": case.success,
                        "correct": case.correct,
                        "confidence": case.confidence if case.confidence is not None else "",
                        "latency_ms": case.latency_ms if case.latency_ms is not None else "",
                        "prompt_tokens": case.prompt_tokens if case.prompt_tokens is not None else "",
                        "completion_tokens": case.completion_tokens if case.completion_tokens is not None else "",
                        "total_tokens": case.total_tokens if case.total_tokens is not None else "",
                        "error_category": case.error_category or "",
                        "error_message": case.error_message or "",
                    }
                )
    return out_path


def _export_strategy_comparison_csv(comparison: BenchmarkComparison, out_path: Path) -> Path:
    fieldnames = [
        "timestamp_utc",
        "dataset_name",
        "eval_dataset_size",
        "reference_dataset_size",
        "few_shot_n_examples",
        "model",
        "strategy",
        "successful_predictions",
        "failed_predictions",
        "failure_rate",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "average_latency_ms",
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_tokens",
        "estimated_total_usd",
        "cost_status",
    ]
    meta = comparison.metadata
    rows: list[tuple[EvaluationResult, CostEstimate]] = [
        (comparison.zero_shot, comparison.zero_shot_cost),
        (comparison.few_shot, comparison.few_shot_cost),
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for res, cost in rows:
            row: dict[str, Any] = {
                "timestamp_utc": meta.timestamp_utc,
                "dataset_name": meta.dataset_name,
                "eval_dataset_size": meta.eval_dataset_size,
                "reference_dataset_size": meta.reference_dataset_size if meta.reference_dataset_size is not None else "",
                "few_shot_n_examples": meta.few_shot_n_examples if res.strategy == "few_shot" else 0,
                "model": meta.model,
                "strategy": res.strategy,
                "successful_predictions": res.successful_predictions,
                "failed_predictions": res.failed_predictions,
                "failure_rate": round(res.failure_rate, 6),
                "accuracy": round(res.accuracy, 6),
                "macro_precision": round(res.macro_precision, 6),
                "macro_recall": round(res.macro_recall, 6),
                "macro_f1": round(res.macro_f1, 6),
                "weighted_precision": round(res.weighted_precision, 6),
                "weighted_recall": round(res.weighted_recall, 6),
                "weighted_f1": round(res.weighted_f1, 6),
                "average_latency_ms": res.stats.average_latency_ms,
                "total_prompt_tokens": res.stats.total_prompt_tokens if res.stats.cases_with_usage else "",
                "total_completion_tokens": res.stats.total_completion_tokens if res.stats.cases_with_usage else "",
                "total_tokens": res.stats.total_tokens if res.stats.cases_with_usage else "",
                "estimated_total_usd": cost.estimated_total_usd if cost.estimated_total_usd is not None else "",
                "cost_status": cost.status,
            }
            writer.writerow(row)
    return out_path


def export_benchmark_reports(
    comparison: BenchmarkComparison,
    reports_dir: str | Path = "reports",
    chart_paths: Mapping[str, Path] | None = None,
) -> dict[str, Path]:
    """Export Markdown summary and CSV prediction/comparison files."""
    target_dir = Path(reports_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    md_path = target_dir / "benchmark_report.md"
    md_path.write_text(
        _build_markdown_report(comparison, reports_dir=target_dir, chart_paths=chart_paths),
        encoding="utf-8",
    )

    cases_csv = _export_case_predictions_csv(comparison, target_dir / "case_predictions.csv")
    summary_csv = _export_strategy_comparison_csv(
        comparison, target_dir / "strategy_comparison.csv"
    )

    return {
        "benchmark_report": md_path,
        "case_predictions": cases_csv,
        "strategy_comparison": summary_csv,
    }
