"""JSON parsing and strict schema validation for PromptBench LLM outputs."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any

from promptbench.dataset import VALID_LABELS

EXPECTED_FIELDS: frozenset[str] = frozenset({"label", "confidence", "reason"})
_CODE_FENCE_PATTERN = re.compile(
    r"^```(?:json)?\s*\r?\n(?P<body>.*?)\r?\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class ResponseParseError(ValueError):
    """Raised when raw LLM output cannot be parsed into a single JSON object."""


class ResponseValidationError(ValueError):
    """Raised when parsed JSON violates the PromptBench classification schema."""


@dataclass(frozen=True)
class ClassificationResult:
    """Validated classification output extracted from an LLM response."""

    label: str
    confidence: float
    reason: str


def _strip_markdown_code_fence(text: str) -> str:
    """Strip a single outer Markdown JSON code fence if present."""
    match = _CODE_FENCE_PATTERN.match(text)
    if match:
        body = match.group("body").strip()
        if "```" not in body:
            return body
    return text


def parse_classification_response(response_text: str) -> ClassificationResult:
    """Parse and strictly validate a raw LLM classification response.

    Accepts a single JSON object (optionally wrapped in one Markdown JSON code
    fence). Rejects empty text, malformed JSON, non-object JSON, multiple JSON
    objects, missing/extra fields, invalid labels, boolean/non-finite/out-of-range
    confidence values, and blank or non-string reasons.
    """
    if not isinstance(response_text, str) or not response_text.strip():
        raise ResponseParseError("Model response is empty.")

    candidate = _strip_markdown_code_fence(response_text.strip())
    if not candidate:
        raise ResponseParseError("Model response is empty after stripping code fence.")

    try:
        parsed: Any = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ResponseParseError(
            f"Malformed JSON in model response (line {exc.lineno}, col {exc.colno})."
        ) from None

    if not isinstance(parsed, dict):
        raise ResponseParseError(
            f"Expected a JSON object, got {type(parsed).__name__}."
        )

    keys = set(parsed.keys())
    missing = sorted(EXPECTED_FIELDS - keys)
    if missing:
        raise ResponseValidationError(
            f"Missing required field(s): {', '.join(missing)}."
        )

    extra = sorted(keys - EXPECTED_FIELDS)
    if extra:
        raise ResponseValidationError(
            f"Unexpected field(s): {', '.join(extra)}."
        )

    raw_label = parsed["label"]
    if not isinstance(raw_label, str) or not raw_label.strip():
        raise ResponseValidationError("Field 'label' must be a non-empty string.")
    label = raw_label.strip()
    if label not in VALID_LABELS:
        raise ResponseValidationError(
            f"Invalid label {label!r}. Allowed: {', '.join(sorted(VALID_LABELS))}."
        )

    raw_confidence = parsed["confidence"]
    if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
        raise ResponseValidationError("Field 'confidence' must be a number between 0 and 1.")
    confidence = float(raw_confidence)
    if not math.isfinite(confidence) or confidence < 0.0 or confidence > 1.0:
        raise ResponseValidationError("Field 'confidence' must be between 0 and 1 inclusive.")

    raw_reason = parsed["reason"]
    if not isinstance(raw_reason, str) or not raw_reason.strip():
        raise ResponseValidationError("Field 'reason' must be a non-empty string.")
    reason = raw_reason.strip()

    return ClassificationResult(label=label, confidence=confidence, reason=reason)
