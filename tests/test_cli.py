"""Unit tests for the PromptBench CLI entry point (mocked, no live Groq calls)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from promptbench.cli import build_parser, run_benchmark_cli
from promptbench.config import GroqConfig
from promptbench.groq_client import GroqClient

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_cases.csv"


def _make_mock_client() -> GroqClient:
    def fake_create(**kwargs: Any) -> Any:
        prompt = kwargs["messages"][0]["content"]
        if "http://" in prompt or "PIN" in prompt or "OTP" in prompt or "password" in prompt:
            label = "phishing"
        elif "refund" in prompt.lower():
            label = "refund_request"
        else:
            label = "legitimate"
        return SimpleNamespace(
            model="llama-3.3-70b-versatile",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {"label": label, "confidence": 0.92, "reason": "Mocked CLI"}
                        )
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=15, total_tokens=65),
        )

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    return GroqClient(GroqConfig(api_key="gsk_fake_cli_secret_123456"), client=sdk)


def test_cli_parser_has_expected_defaults() -> None:
    args = build_parser().parse_args([])
    assert args.dataset == "data/sample_cases.csv"
    assert args.reference_per_class == 5
    assert args.n_examples == 3
    assert args.output_dir == "reports"


def test_cli_runs_complete_mocked_benchmark_and_writes_outputs(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_reports"
    lines: list[str] = []

    exit_code = run_benchmark_cli(
        argv=[
            "--dataset",
            str(SAMPLE_CSV),
            "--reference-per-class",
            "5",
            "--n-examples",
            "3",
            "--output-dir",
            str(out_dir),
        ],
        client=_make_mock_client(),
        output_fn=lines.append,
    )

    assert exit_code == 0
    joined = "\n".join(lines)
    assert "PromptBench completed" in joined
    assert "gsk_fake_cli_secret_123456" not in joined
    assert (out_dir / "benchmark_report.md").is_file()
    assert (out_dir / "case_predictions.csv").is_file()
    assert (out_dir / "strategy_comparison.csv").is_file()
    assert (out_dir / "figures" / "strategy_comparison.png").is_file()


def test_cli_handles_missing_dataset_and_missing_api_key_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    lines: list[str] = []
    code = run_benchmark_cli(
        argv=["--dataset", str(tmp_path / "missing.csv")],
        client=_make_mock_client(),
        output_fn=lines.append,
    )
    assert code == 1
    assert "PromptBench error:" in lines[0]

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    lines2: list[str] = []
    code2 = run_benchmark_cli(
        argv=["--dataset", str(SAMPLE_CSV)],
        client=None,
        output_fn=lines2.append,
    )
    assert code2 == 1
    assert "GROQ_API_KEY" in lines2[0]
