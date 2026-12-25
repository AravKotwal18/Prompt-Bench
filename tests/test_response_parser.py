"""Unit tests for PromptBench JSON response parsing and schema validation."""

from __future__ import annotations

import pytest

from promptbench.response_parser import (
    ClassificationResult,
    ResponseParseError,
    ResponseValidationError,
    parse_classification_response,
)


@pytest.mark.parametrize("label", ["legitimate", "phishing", "refund_request"])
def test_parse_valid_json_for_all_permitted_labels(label: str) -> None:
    raw = f'{{"label": "{label}", "confidence": 0.92, "reason": "  Clear indicator.  "}}'
    result = parse_classification_response(raw)
    assert result == ClassificationResult(
        label=label,
        confidence=0.92,
        reason="Clear indicator.",
    )


def test_parse_valid_json_inside_markdown_code_fence_and_whitespace() -> None:
    raw = (
        "\n\n```json\n"
        '{\n  "label": "phishing",\n  "confidence": 0.85,\n  "reason": "Asks for PIN"\n}\n'
        "```\n\n"
    )
    result = parse_classification_response(raw)
    assert result.label == "phishing"
    assert result.confidence == 0.85
    assert result.reason == "Asks for PIN"


@pytest.mark.parametrize("boundary", [0, 1, 0.0, 1.0])
def test_parse_accepts_confidence_boundaries(boundary: int | float) -> None:
    raw = f'{{"label": "legitimate", "confidence": {boundary}, "reason": "Boundary test"}}'
    result = parse_classification_response(raw)
    assert result.confidence == float(boundary)


@pytest.mark.parametrize("bad_conf", [-0.01, 1.01, "true", "false", '"0.9"', "null"])
def test_parse_rejects_invalid_boolean_and_out_of_range_confidence(
    bad_conf: float | str,
) -> None:
    raw = f'{{"label": "legitimate", "confidence": {bad_conf}, "reason": "Test"}}'
    with pytest.raises(ResponseValidationError, match="confidence"):
        parse_classification_response(raw)


def test_parse_rejects_missing_and_unexpected_fields() -> None:
    with pytest.raises(ResponseValidationError, match="Missing required"):
        parse_classification_response('{"label": "phishing", "confidence": 0.9}')

    with pytest.raises(ResponseValidationError, match="Unexpected"):
        parse_classification_response(
            '{"label": "phishing", "confidence": 0.9, "reason": "Ok", "extra": 1}'
        )


def test_parse_rejects_invalid_label() -> None:
    raw = '{"label": "spam", "confidence": 0.8, "reason": "Looks like spam"}'
    with pytest.raises(ResponseValidationError, match="Invalid label"):
        parse_classification_response(raw)


@pytest.mark.parametrize("bad_reason", ['""', '"   "', "123", "null"])
def test_parse_rejects_empty_or_non_string_reason(bad_reason: str) -> None:
    raw = f'{{"label": "refund_request", "confidence": 0.7, "reason": {bad_reason}}}'
    with pytest.raises(ResponseValidationError, match="reason"):
        parse_classification_response(raw)


@pytest.mark.parametrize(
    "bad_raw",
    [
        "",
        "   \n\t ",
        "```\n```",
        '{"label": "phishing", "confidence": 0.9',
        "Not JSON at all",
        '[{"label": "phishing", "confidence": 0.9, "reason": "Array"}]',
        '"just a string"',
        "42",
        '{"label": "phishing", "confidence": 0.9, "reason": "A"} {"label": "legitimate", "confidence": 0.8, "reason": "B"}',
    ],
)
def test_parse_rejects_empty_malformed_non_object_and_multiple_json(bad_raw: str) -> None:
    with pytest.raises(ResponseParseError):
        parse_classification_response(bad_raw)
