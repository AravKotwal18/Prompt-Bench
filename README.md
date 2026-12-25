# PromptBench

A modular Python LLM benchmarking harness that evaluates open-source LLMs through the Groq API on labeled financial-support and phishing-detection examples.

## Project Objective
- Compare prompt templates and open-source models systematically on a labeled classification dataset (`legitimate`, `phishing`, `refund_request`).
- Measure accuracy, per-class performance, latency, and formatting reliability using reproducible JSON/chart reports.

## Current Milestones
- [x] **Milestone P0:** Project foundation, 60-example synthetic dataset (`data/sample_cases.csv`), Pandas loader & validator (`src/promptbench/dataset.py`), and `pytest` unit tests (`tests/test_dataset.py`).
- [x] **Milestone P1:** Environment configuration (`src/promptbench/config.py`), reusable Groq API client wrapper (`src/promptbench/groq_client.py`), and mocked unit tests (`tests/test_config.py`, `tests/test_groq_client.py`).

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
│       └── groq_client.py
├── tests/
│   ├── test_config.py
│   ├── test_dataset.py
│   └── test_groq_client.py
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
