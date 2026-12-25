"""Zero-shot and few-shot prompt construction for PromptBench."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from promptbench.dataset import VALID_LABELS
from promptbench.groq_client import GroqClient, LLMResponse, TokenUsage
from promptbench.response_parser import ClassificationResult, parse_classification_response

PROMPT_STRATEGIES: frozenset[str] = frozenset({"zero_shot", "few_shot"})

LABEL_DEFINITIONS: dict[str, str] = {
    "legitimate": (
        "Normal customer account, billing, card, transfer, or support inquiries "
        "without credential-theft indicators or a refund request."
    ),
    "phishing": (
        "Attempts to steal passwords, PINs, OTPs, CVVs, or card numbers, or to "
        "trick users into clicking suspicious links or sending gift cards."
    ),
    "refund_request": (
        "Genuine customer requests asking for money back due to duplicate charges, "
        "cancellations, undelivered or damaged orders, or billing errors."
    ),
}

_TASK_HEADER = (
    "You are a financial-support message classifier.\n"
    "Classify the input message into exactly one of the following three labels:\n"
    f"- legitimate: {LABEL_DEFINITIONS['legitimate']}\n"
    f"- phishing: {LABEL_DEFINITIONS['phishing']}\n"
    f"- refund_request: {LABEL_DEFINITIONS['refund_request']}"
)

_OUTPUT_CONTRACT = (
    "Return ONLY one valid JSON object using this exact structure, with no extra "
    "text or markdown outside the JSON:\n"
    "{\n"
    '  "label": "phishing",\n'
    '  "confidence": 0.95,\n'
    '  "reason": "Explanation of the classification."\n'
    "}\n"
    "Rules:\n"
    "- Use only one of the three permitted labels: legitimate, phishing, refund_request.\n"
    "- Set confidence to a number between 0 and 1.\n"
    "- Keep reason concise."
)


def _validate_case_text(case_text: str) -> str:
    if not isinstance(case_text, str) or not case_text.strip():
        raise ValueError("case_text must be a non-empty string")
    return case_text.strip()


def _normalize_examples(
    examples: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    if isinstance(examples, pd.DataFrame):
        records = examples.to_dict(orient="records")
    elif isinstance(examples, Sequence) and not isinstance(examples, (str, bytes)):
        records = list(examples)
    else:
        raise TypeError("examples must be a pandas DataFrame or sequence of mappings")

    normalized: list[dict[str, str]] = []
    for row in records:
        if not isinstance(row, Mapping):
            raise TypeError("Each example must be a mapping with 'text' and 'label'")
        raw_text = row.get("text")
        raw_label = row.get("label")
        raw_id = row.get("id")

        if not isinstance(raw_text, str) or not raw_text.strip():
            raise ValueError("Each example must contain a non-empty 'text' string")
        if not isinstance(raw_label, str) or raw_label.strip() not in VALID_LABELS:
            raise ValueError(
                f"Invalid example label: {raw_label!r}. "
                f"Allowed: {', '.join(sorted(VALID_LABELS))}"
            )

        normalized.append(
            {
                "id": str(raw_id).strip() if raw_id is not None else "",
                "text": raw_text.strip(),
                "label": raw_label.strip(),
            }
        )
    return normalized


def select_few_shot_examples(
    examples: pd.DataFrame | Sequence[Mapping[str, Any]],
    n_examples: int = 3,
    exclude_id: str | None = None,
    exclude_text: str | None = None,
) -> list[dict[str, str]]:
    """Deterministically select up to ``n_examples`` eligible examples.

    Excludes any example matching ``exclude_id`` or ``exclude_text``, then selects
    examples in deterministic round-robin order across sorted labels so classes
    stay balanced when possible.
    """
    if isinstance(n_examples, bool) or not isinstance(n_examples, int) or n_examples < 1:
        raise ValueError("n_examples must be a positive integer")

    normalized = _normalize_examples(examples)
    cleaned_exclude_id = exclude_id.strip() if isinstance(exclude_id, str) and exclude_id.strip() else None
    cleaned_exclude_text = (
        exclude_text.strip() if isinstance(exclude_text, str) and exclude_text.strip() else None
    )

    eligible: list[dict[str, str]] = []
    for ex in normalized:
        if cleaned_exclude_id is not None and ex["id"] == cleaned_exclude_id:
            continue
        if cleaned_exclude_text is not None and ex["text"] == cleaned_exclude_text:
            continue
        eligible.append(ex)

    if len(eligible) < n_examples:
        raise ValueError(
            f"Not enough eligible examples: requested {n_examples}, found {len(eligible)}."
        )

    buckets: dict[str, list[dict[str, str]]] = {label: [] for label in sorted(VALID_LABELS)}
    for ex in eligible:
        buckets[ex["label"]].append(ex)

    selected: list[dict[str, str]] = []
    while len(selected) < n_examples:
        added_in_round = False
        for label in sorted(VALID_LABELS):
            if buckets[label] and len(selected) < n_examples:
                selected.append(buckets[label].pop(0))
                added_in_round = True
        if not added_in_round:
            break

    return selected


def build_zero_shot_prompt(case_text: str) -> str:
    """Build a zero-shot classification prompt with no labeled examples."""
    cleaned = _validate_case_text(case_text)
    return (
        f"{_TASK_HEADER}\n\n"
        f"{_OUTPUT_CONTRACT}\n\n"
        "Input message to classify:\n"
        f'"""\n{cleaned}\n"""'
    )


def build_few_shot_prompt(
    case_text: str,
    examples: pd.DataFrame | Sequence[Mapping[str, Any]],
    n_examples: int = 3,
    exclude_id: str | None = None,
) -> str:
    """Build a few-shot classification prompt using deterministic reference examples."""
    cleaned = _validate_case_text(case_text)
    chosen = select_few_shot_examples(
        examples=examples,
        n_examples=n_examples,
        exclude_id=exclude_id,
        exclude_text=cleaned,
    )

    formatted_examples = "\n".join(
        f'Example {idx}: "{ex["text"]}" -> {{"label": "{ex["label"]}"}}'
        for idx, ex in enumerate(chosen, start=1)
    )

    return (
        f"{_TASK_HEADER}\n\n"
        f"{_OUTPUT_CONTRACT}\n\n"
        "Reference examples:\n"
        f"{formatted_examples}\n\n"
        "Input message to classify:\n"
        f'"""\n{cleaned}\n"""'
    )


@dataclass(frozen=True)
class ClassificationOutcome:
    """Validated classification paired with the original ``LLMResponse`` metadata."""

    classification: ClassificationResult
    raw_response: LLMResponse

    @property
    def label(self) -> str:
        return self.classification.label

    @property
    def confidence(self) -> float:
        return self.classification.confidence

    @property
    def reason(self) -> str:
        return self.classification.reason

    @property
    def model(self) -> str:
        return self.raw_response.model

    @property
    def latency_ms(self) -> float:
        return self.raw_response.latency_ms

    @property
    def token_usage(self) -> TokenUsage | None:
        return self.raw_response.token_usage


def classify_case(
    case_text: str,
    client: GroqClient,
    strategy: str = "zero_shot",
    examples: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    n_examples: int = 3,
    exclude_id: str | None = None,
    model: str | None = None,
) -> ClassificationOutcome:
    """Build a prompt, query Groq, and return a validated ``ClassificationOutcome``."""
    if strategy not in PROMPT_STRATEGIES:
        allowed = ", ".join(sorted(PROMPT_STRATEGIES))
        raise ValueError(f"Unknown strategy {strategy!r}. Allowed: {allowed}")

    if strategy == "zero_shot":
        prompt = build_zero_shot_prompt(case_text)
    else:
        if examples is None:
            raise ValueError("examples must be provided when strategy='few_shot'")
        prompt = build_few_shot_prompt(
            case_text=case_text,
            examples=examples,
            n_examples=n_examples,
            exclude_id=exclude_id,
        )

    raw_response = client.generate(prompt=prompt, model=model)
    classification = parse_classification_response(raw_response.text)
    return ClassificationOutcome(classification=classification, raw_response=raw_response)
