# PromptBench

A modular Python LLM benchmarking harness that evaluates open-source LLMs through the Groq API on labeled financial-support and phishing-detection examples.

## Project Objective
- Compare prompt templates and open-source models systematically on a labeled classification dataset (`legitimate`, `phishing`, `refund_request`).
- Measure accuracy, per-class performance, latency, and formatting reliability using reproducible JSON/chart reports.

## Current Milestone
- [x] **Milestone P0:** Project foundation, 60-example synthetic dataset (`data/sample_cases.csv`), Pandas loader & validator (`src/promptbench/dataset.py`), and `pytest` unit tests (`tests/test_dataset.py`).

## Project Structure
```text
PromptBench/
├── data/
│   └── sample_cases.csv
├── src/
│   └── promptbench/
│       ├── __init__.py
│       └── dataset.py
├── tests/
│   └── test_dataset.py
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

## Running Tests
```powershell
pytest
```
