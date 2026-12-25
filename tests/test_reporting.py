"""Unit tests for PromptBench Markdown and CSV benchmark reporting."""

from __future__ import annotations

import csv
from pathlib import Path

from promptbench.benchmark import compare_evaluations
from promptbench.reporting import export_benchmark_reports
from tests.test_benchmark import _make_eval_result


def test_export_benchmark_reports_writes_markdown_and_csvs_without_secrets(
    tmp_path: Path,
) -> None:
    zs = _make_eval_result("zero_shot", accuracy=0.5, macro_f1=0.5, failed_predictions=1)
    fs = _make_eval_result("few_shot", accuracy=1.0, macro_f1=1.0, failed_predictions=0)
    comp = compare_evaluations(
        zs,
        fs,
        dataset_name="sample_cases",
        reference_dataset_size=15,
        few_shot_n_examples=3,
        timestamp_utc="2026-12-25T22:50:00Z",
    )

    outputs = export_benchmark_reports(comp, reports_dir=tmp_path / "reports")
    md_text = outputs["benchmark_report"].read_text(encoding="utf-8")

    assert "# PromptBench Benchmark Report" in md_text
    assert "2026-12-25T22:50:00Z" in md_text
    assert "llama-3.3-70b-versatile" in md_text
    assert "Zero-Shot" in md_text
    assert "Few-Shot" in md_text
    assert "Confusion Matrix" in md_text
    assert "Estimated API Cost" in md_text
    assert "gsk_fake_eval_key_123456" not in md_text

    with outputs["case_predictions"].open("r", encoding="utf-8") as fh:
        case_rows = list(csv.DictReader(fh))
    assert len(case_rows) == 4
    assert any(r["success"] == "False" and r["error_category"] == "rate_limit" for r in case_rows)
    assert all("gsk_" not in str(r) for r in case_rows)

    with outputs["strategy_comparison"].open("r", encoding="utf-8") as fh:
        summary_rows = list(csv.DictReader(fh))
    assert len(summary_rows) == 2
    assert {r["strategy"] for r in summary_rows} == {"zero_shot", "few_shot"}
