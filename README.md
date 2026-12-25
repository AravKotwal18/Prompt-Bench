# PromptBench

A modular Python LLM benchmarking harness that evaluates open-source LLMs through the Groq API on labeled financial-support and phishing-detection examples.

## Project Objective
- Compare prompt templates and open-source models systematically on a labeled classification dataset (`legitimate`, `phishing`, `refund_request`).
- Measure accuracy, per-class performance, latency, and formatting reliability using reproducible JSON/chart reports.

## Current Milestones
- [x] **Milestone P0:** Project foundation, 60-example synthetic dataset (`data/sample_cases.csv`), Pandas loader & validator (`src/promptbench/dataset.py`), and `pytest` unit tests (`tests/test_dataset.py`).
- [x] **Milestone P1:** Environment configuration (`src/promptbench/config.py`), reusable Groq API client wrapper (`src/promptbench/groq_client.py`), and mocked unit tests (`tests/test_config.py`, `tests/test_groq_client.py`).
- [x] **Milestone P2:** Zero-shot and few-shot prompting strategies (`src/promptbench/prompts.py`, `tests/test_prompts.py`).
- [x] **Milestone P3:** JSON response parsing and strict schema validation (`src/promptbench/response_parser.py`, `tests/test_response_parser.py`).
- [x] **Milestone P4:** Batch evaluation engine, leakage prevention, and classification metrics (`src/promptbench/evaluator.py`, `tests/test_evaluator.py`).
- [x] **Milestone P5:** Benchmark comparison, configurable cost estimation, Matplotlib charts, and Markdown/CSV reporting (`benchmark.py`, `cost.py`, `visualization.py`, `reporting.py`).
- [x] **Milestone P6:** Stratified dataset splitting, `pyproject.toml` package discovery, relative report chart links, CLI entry point (`src/promptbench/cli.py`), and end-to-end integration tests.

## Prompting Strategies
- **Zero-shot prompting** sends only the task description, label definitions (`legitimate`, `phishing`, `refund_request`), JSON output contract, and the input message — with no labeled examples.
- **Few-shot prompting** uses the exact same instructions and JSON output contract, plus deterministic, balanced reference examples drawn from the dataset while excluding the target case itself (`exclude_id` and `exclude_text`).

```python
from promptbench.config import load_groq_config
from promptbench.dataset import load_dataset
from promptbench.groq_client import GroqClient
from promptbench.prompts import classify_case

df = load_dataset("data/sample_cases.csv")
client = GroqClient(load_groq_config())

zero_shot_resp = classify_case("Can I get a PDF receipt?", client=client, strategy="zero_shot")
few_shot_resp = classify_case(
    "Can I get a PDF receipt?",
    client=client,
    strategy="few_shot",
    examples=df,
    n_examples=3,
)
```

## Response Parsing & Validation
Raw LLM text cannot be trusted directly because models can wrap JSON in Markdown fences, return malformed syntax, invent labels, output boolean/out-of-range confidence values, or include extra fields. `parse_classification_response()` in `src/promptbench/response_parser.py`:
1. Strips a single outer Markdown JSON code fence (if present) and parses strictly with `json.loads()` (raising `ResponseParseError` on empty, malformed, non-object, or multi-object outputs without silently repairing JSON).
2. Validates the exact schema (`label` in `legitimate | phishing | refund_request`, numeric non-boolean `confidence` in `[0, 1]`, non-empty `reason`), raising `ResponseValidationError` on violations.

```python
from promptbench.response_parser import parse_classification_response

raw = '```json\n{"label": "phishing", "confidence": 0.95, "reason": "Asks for PIN"}\n```'
result = parse_classification_response(raw)
# ClassificationResult(label='phishing', confidence=0.95, reason='Asks for PIN')
```

## Evaluation Engine & Metrics
`evaluate_dataset()` in `src/promptbench/evaluator.py` runs each row of an evaluation DataFrame through `classify_case()`, separates `reference_df` from `eval_df` (rejecting overlapping IDs in `few_shot` mode), records failed predictions (`error_category`, sanitized `error_message`) without inventing labels, and computes metrics strictly over successful predictions:
- **Accuracy:** Fraction of successful predictions matching the actual label.
- **Per-class Precision, Recall, F1:** Computed one-vs-rest for `legitimate`, `phishing`, and `refund_request` (zero denominators safely return `0.0`).
- **Macro vs. Weighted Averages:** Macro averages take the unweighted mean across all three fixed classes; weighted averages weight each class metric by its actual support.
- **Confusion Matrix:** 3 × 3 matrix where rows represent actual labels and columns represent predicted labels in fixed order `("legitimate", "phishing", "refund_request")`.

> **Note:** Real API benchmarking requires a valid `GROQ_API_KEY` in `.env`. Automated tests use mocked Groq responses.

```python
from promptbench.config import load_groq_config
from promptbench.dataset import load_dataset, split_reference_and_eval
from promptbench.evaluator import evaluate_dataset
from promptbench.groq_client import GroqClient

df = load_dataset("data/sample_cases.csv")
ref_df, eval_df = split_reference_and_eval(df, reference_per_class=5)

client = GroqClient(load_groq_config())
result = evaluate_dataset(eval_df, client=client, strategy="few_shot", reference_df=ref_df)
```

## Benchmark Comparison, Cost Estimation & Reporting
- **Comparison (`src/promptbench/benchmark.py`):** `compare_evaluations()` aligns zero-shot and few-shot `EvaluationResult` objects on the exact same evaluation dataset and model, computing metric deltas (`few_shot - zero_shot`) without re-running API calls.
- **Cost Estimation (`src/promptbench/cost.py`):** Uses `DEFAULT_MODEL_PRICING` (USD per 1M tokens) and reported `TokenUsage` to estimate input, output, and total USD costs. Missing token usage or unknown models return `available=False` instead of fabricated numbers.
  - **Pricing provenance & caveat:** Official Groq pricing is published at https://groq.com/pricing. The built-in `DEFAULT_MODEL_PRICING` values are **unverified reference estimates** (not live-verified in this environment as of `2026-12-25`) and must be rechecked because provider pricing can change. Always supply your own `pricing_table` when exact estimates matter:
    ```python
    from promptbench.cost import ModelPricing
    custom_pricing = {"llama-3.3-70b-versatile": ModelPricing(input_per_1m_usd=0.59, output_per_1m_usd=0.79)}
    ```
- **Visualizations (`src/promptbench/visualization.py`):** `generate_benchmark_charts()` saves 4 PNG charts to `reports/figures/` (`strategy_comparison.png`, `per_class_f1.png`, `confusion_matrices.png`, `efficiency_comparison.png`).
- **Reports (`src/promptbench/reporting.py`):** `export_benchmark_reports()` writes `reports/benchmark_report.md`, `reports/case_predictions.csv`, and `reports/strategy_comparison.csv` (all gitignored).

```python
from promptbench.benchmark import compare_evaluations
from promptbench.config import load_groq_config
from promptbench.dataset import load_dataset, split_reference_and_eval
from promptbench.evaluator import evaluate_dataset
from promptbench.groq_client import GroqClient
from promptbench.reporting import export_benchmark_reports
from promptbench.visualization import generate_benchmark_charts

df = load_dataset("data/sample_cases.csv")
ref_df, eval_df = split_reference_and_eval(df, reference_per_class=5)
client = GroqClient(load_groq_config())

zs = evaluate_dataset(eval_df, client=client, strategy="zero_shot")
fs = evaluate_dataset(eval_df, client=client, strategy="few_shot", reference_df=ref_df)

comparison = compare_evaluations(zs, fs, dataset_name="sample_cases", reference_dataset_size=len(ref_df))
charts = generate_benchmark_charts(comparison, output_dir="reports/figures")
reports = export_benchmark_reports(comparison, reports_dir="reports", chart_paths=charts)
```

## Running the CLI Benchmark
After installing the package in editable mode (`pip install --no-build-isolation --no-deps -e .`), run the full benchmark from the command line using either `promptbench` or `python -m promptbench.cli`:

```powershell
promptbench --help
python -m promptbench.cli --help
python -m promptbench.cli --dataset data/sample_cases.csv --reference-per-class 5 --n-examples 3 --output-dir reports
```

## Live Smoke-Test Verification (Simulated Subset)
A controlled live Groq smoke test was executed against a 9-row stratified subset of `data/sample_cases.csv` (`3` reference rows: 1/class; `6` evaluation rows: 2/class) using `openai/gpt-oss-20b`:
- **Zero-shot:** `6/6` successful predictions, `0` failed, strict JSON validation passed (`1.0000` accuracy, `459.39 ms` avg latency, `2,495` total tokens).
- **Few-shot (`n_examples=3`):** `6/6` successful predictions, `0` failed, strict JSON validation passed (`1.0000` accuracy, `2,398.13 ms` avg latency, `3,098` total tokens).
- **Cost reporting:** Explicitly reported as `Unavailable (unknown_model_pricing)` because `openai/gpt-oss-20b` has no entry in `DEFAULT_MODEL_PRICING`.
- **Caveat:** Six synthetic evaluation cases verify end-to-end live API integration and JSON validation only; they do **not** establish real-world classification accuracy.

> **Limitations:** Evaluation uses synthetic data, and API cost figures are reference estimates in USD per 1M tokens — not exact Groq billing invoices.

## Project Structure
```text
PromptBench/
├── data/
│   └── sample_cases.csv
├── src/
│   └── promptbench/
│       ├── __init__.py
│       ├── benchmark.py
│       ├── cli.py
│       ├── config.py
│       ├── cost.py
│       ├── dataset.py
│       ├── evaluator.py
│       ├── groq_client.py
│       ├── prompts.py
│       ├── reporting.py
│       ├── response_parser.py
│       └── visualization.py
├── tests/
│   ├── test_benchmark.py
│   ├── test_cli.py
│   ├── test_config.py
│   ├── test_cost.py
│   ├── test_dataset.py
│   ├── test_e2e_pipeline.py
│   ├── test_evaluator.py
│   ├── test_groq_client.py
│   ├── test_prompts.py
│   ├── test_reporting.py
│   ├── test_response_parser.py
│   └── test_visualization.py
├── reports/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

## Setup
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
Copy-Item .env.example .env
```

Add your key and optional model override in `.env`:
- `GROQ_API_KEY` — your Groq API key (never commit `.env`)
- `GROQ_MODEL` — model identifier override (code default: `llama-3.3-70b-versatile`). Model availability varies by Groq account and over time (for example, `llama-3.3-70b-versatile` returned `404 model_not_found` on one test account where `openai/gpt-oss-20b` was available). Set `GROQ_MODEL=<your-available-model>` in `.env` or pass `--model <your-available-model>` to the CLI.
- `GROQ_TIMEOUT_SECONDS` — request timeout in seconds (default: `30`)

## Running Tests
```powershell
pytest
```
