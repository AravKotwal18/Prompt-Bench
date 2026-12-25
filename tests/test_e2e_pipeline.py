"""End-to-end mocked pipeline integration test for PromptBench (P6)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from promptbench.benchmark import compare_evaluations
from promptbench.config import GroqConfig
from promptbench.dataset import load_dataset, split_reference_and_eval
from promptbench.evaluator import evaluate_dataset
from promptbench.groq_client import GroqClient
from promptbench.reporting import export_benchmark_reports
from promptbench.visualization import generate_benchmark_charts

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_cases.csv"


def test_full_mocked_pipeline_from_csv_to_charts_and_reports(tmp_path: Path) -> None:
    df = load_dataset(SAMPLE_CSV)
    reference_df, eval_df = split_reference_and_eval(df, reference_per_class=5)

    assert len(reference_df) == 15
    assert len(eval_df) == 45
    assert set(reference_df["id"]).isdisjoint(set(eval_df["id"]))

    sent_prompts: list[str] = []

    def fake_create(**kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        sent_prompts.append(prompt)
        # Verify few-shot prompts only pull examples from reference_df (case_001..005, 021..025, 041..045)
        if "Reference examples:" in prompt:
            for eval_text in eval_df["text"]:
                assert f'Example 1: "{eval_text}"' not in prompt
        label = "phishing" if "http://" in prompt or "PIN" in prompt else "legitimate"
        return SimpleNamespace(
            model="llama-3.3-70b-versatile",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {"label": label, "confidence": 0.88, "reason": "Mocked e2e"}
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=70, completion_tokens=20, total_tokens=90),
        )

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    client = GroqClient(GroqConfig(api_key="gsk_fake_e2e_secret_0000"), client=sdk)

    zs = evaluate_dataset(eval_df, client=client, strategy="zero_shot")
    fs = evaluate_dataset(
        eval_df, client=client, strategy="few_shot", reference_df=reference_df, n_examples=3
    )
    assert zs.total_cases == 45
    assert fs.total_cases == 45
    assert len(sent_prompts) == 90

    comparison = compare_evaluations(
        zs,
        fs,
        dataset_name="sample_cases",
        reference_dataset_size=len(reference_df),
        few_shot_n_examples=3,
    )
    reports_dir = tmp_path / "reports"
    charts = generate_benchmark_charts(comparison, output_dir=reports_dir / "figures")
    reports = export_benchmark_reports(comparison, reports_dir=reports_dir, chart_paths=charts)

    for path in list(charts.values()) + list(reports.values()):
        assert path.is_file()
        assert path.stat().st_size > 0

    md_text = reports["benchmark_report"].read_text(encoding="utf-8")
    assert "![strategy_comparison](figures/strategy_comparison.png)" in md_text
    assert "gsk_fake_e2e_secret_0000" not in md_text
