"""Command-line entry point for running PromptBench benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path

from promptbench.benchmark import compare_evaluations
from promptbench.config import ConfigurationError, load_groq_config
from promptbench.dataset import DatasetValidationError, load_dataset, split_reference_and_eval
from promptbench.evaluator import evaluate_dataset
from promptbench.groq_client import GroqClient, GroqClientError
from promptbench.reporting import export_benchmark_reports
from promptbench.visualization import generate_benchmark_charts

OutputFn = Callable[[str], None]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the PromptBench CLI."""
    parser = argparse.ArgumentParser(
        prog="promptbench",
        description="Run zero-shot vs. few-shot Groq classification benchmarks.",
    )
    parser.add_argument(
        "--dataset",
        default="data/sample_cases.csv",
        help="Path to the labeled CSV dataset (default: data/sample_cases.csv).",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Optional dataset identifier recorded in reports (defaults to CSV stem).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional Groq model override (defaults to GROQ_MODEL or config default).",
    )
    parser.add_argument(
        "--reference-per-class",
        type=int,
        default=5,
        help="Number of examples per class placed in the few-shot reference set (default: 5).",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=3,
        help="Number of few-shot examples included per prompt (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        default="reports",
        help="Directory where Markdown, CSV, and figure outputs are saved (default: reports).",
    )
    return parser


def run_benchmark_cli(
    argv: Sequence[str] | None = None,
    client: GroqClient | None = None,
    output_fn: OutputFn = print,
) -> int:
    """Execute the end-to-end PromptBench benchmark pipeline from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        df = load_dataset(args.dataset)
        reference_df, eval_df = split_reference_and_eval(
            df, reference_per_class=args.reference_per_class
        )

        if client is None:
            config = load_groq_config(model=args.model)
            active_client = GroqClient(config)
            resolved_model = config.model
        else:
            active_client = client
            resolved_model = (args.model or client.config.model).strip()

        dataset_name = args.dataset_name or Path(args.dataset).stem
        output_dir = Path(args.output_dir)

        zs_result = evaluate_dataset(
            eval_df=eval_df,
            client=active_client,
            strategy="zero_shot",
            model=resolved_model,
        )
        fs_result = evaluate_dataset(
            eval_df=eval_df,
            client=active_client,
            strategy="few_shot",
            reference_df=reference_df,
            n_examples=args.n_examples,
            model=resolved_model,
        )

        comparison = compare_evaluations(
            zero_shot_result=zs_result,
            few_shot_result=fs_result,
            dataset_name=dataset_name,
            reference_dataset_size=len(reference_df),
            few_shot_n_examples=args.n_examples,
        )
        charts = generate_benchmark_charts(comparison, output_dir=output_dir / "figures")
        reports = export_benchmark_reports(
            comparison, reports_dir=output_dir, chart_paths=charts
        )

        output_fn(f"PromptBench completed ({resolved_model} on {dataset_name}):")
        output_fn(
            f"- Zero-Shot Accuracy: {zs_result.accuracy:.4f} "
            f"({zs_result.successful_predictions}/{zs_result.total_cases} ok)"
        )
        output_fn(
            f"- Few-Shot Accuracy:  {fs_result.accuracy:.4f} "
            f"({fs_result.successful_predictions}/{fs_result.total_cases} ok)"
        )
        output_fn(f"- Report: {reports['benchmark_report']}")
        return 0

    except (
        FileNotFoundError,
        DatasetValidationError,
        ConfigurationError,
        GroqClientError,
        ValueError,
        OSError,
    ) as exc:
        output_fn(f"PromptBench error: {exc}")
        return 1


def main() -> int:
    """Console script entry point."""
    return run_benchmark_cli()


if __name__ == "__main__":
    raise SystemExit(main())
