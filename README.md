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

## Project Structure
```text
PromptBench/
├── data/
│   └── sample_cases.csv
├── src/
│   └── promptbench/
│       ├── __init__.py
│       ├── config.py
│       ├── dataset.py
│       ├── groq_client.py
│       ├── prompts.py
│       └── response_parser.py
├── tests/
│   ├── test_config.py
│   ├── test_dataset.py
│   ├── test_groq_client.py
│   ├── test_prompts.py
│   └── test_response_parser.py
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
Copy-Item .env.example .env
```

Add your key and optional model override in `.env`:
- `GROQ_API_KEY` — your Groq API key (never commit `.env`)
- `GROQ_MODEL` — default model (default: `llama-3.3-70b-versatile`)
- `GROQ_TIMEOUT_SECONDS` — request timeout in seconds (default: `30`)

## Running Tests
```powershell
pytest
```
