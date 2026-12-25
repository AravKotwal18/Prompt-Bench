"""Unit tests for PromptBench Matplotlib visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from promptbench.benchmark import compare_evaluations
from promptbench.visualization import generate_benchmark_charts
from tests.test_benchmark import _make_eval_result


def test_generate_benchmark_charts_creates_all_four_pngs_and_closes_figures(
    tmp_path: Path,
) -> None:
    zs = _make_eval_result("zero_shot", accuracy=0.75, macro_f1=0.72, latency_ms=110.0)
    fs = _make_eval_result("few_shot", accuracy=0.90, macro_f1=0.88, latency_ms=160.0)
    comp = compare_evaluations(zs, fs, dataset_name="sample_cases")

    out_dir = tmp_path / "nested" / "figures"
    paths = generate_benchmark_charts(comp, output_dir=out_dir)

    assert set(paths.keys()) == {
        "strategy_comparison",
        "per_class_f1",
        "confusion_matrices",
        "efficiency_comparison",
    }
    for chart_path in paths.values():
        assert chart_path.is_file()
        assert chart_path.stat().st_size > 0

    assert plt.get_fignums() == []


def test_generate_benchmark_charts_handles_missing_cost_and_latency(tmp_path: Path) -> None:
    zs = _make_eval_result("zero_shot", cases_with_usage=0, failed_predictions=1)
    # Force 0 successful predictions on zs to test missing latency branch too
    zs_no_success = zs.__class__(
        **{**zs.__dict__, "successful_predictions": 0, "failed_predictions": 2, "failure_rate": 1.0}
    )
    fs = _make_eval_result("few_shot", cases_with_usage=0)
    comp = compare_evaluations(zs_no_success, fs)

    paths = generate_benchmark_charts(comp, output_dir=tmp_path / "figs")
    assert all(p.is_file() for p in paths.values())
    assert plt.get_fignums() == []
