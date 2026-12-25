"""Unit tests for PromptBench zero-shot and few-shot prompting strategies."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from promptbench.config import GroqConfig
from promptbench.dataset import load_dataset
from promptbench.groq_client import GroqClient
from promptbench.prompts import (
    ClassificationOutcome,
    build_few_shot_prompt,
    build_zero_shot_prompt,
    classify_case,
    select_few_shot_examples,
)
from promptbench.response_parser import ResponseParseError, ResponseValidationError

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_cases.csv"


def _make_sample_examples() -> list[dict[str, str]]:
    return [
        {"id": "ex_1", "text": "Where can I download my invoice?", "label": "legitimate"},
        {"id": "ex_2", "text": "Click http://steal.example to verify PIN.", "label": "phishing"},
        {"id": "ex_3", "text": "Please refund my duplicate $20 charge.", "label": "refund_request"},
        {"id": "ex_4", "text": "How do I enable 2FA on my card?", "label": "legitimate"},
    ]


def test_zero_shot_prompt_has_labels_contract_and_no_examples() -> None:
    prompt = build_zero_shot_prompt("I was billed twice for my subscription.")
    assert "legitimate" in prompt
    assert "phishing" in prompt
    assert "refund_request" in prompt
    assert '"label"' in prompt
    assert '"confidence"' in prompt
    assert '"reason"' in prompt
    assert "Reference examples:" not in prompt
    assert "Example 1:" not in prompt


def test_few_shot_prompt_includes_requested_examples_and_consistent_contract() -> None:
    examples = _make_sample_examples()
    zs_prompt = build_zero_shot_prompt("Test case text")
    fs_prompt = build_few_shot_prompt("Test case text", examples=examples, n_examples=3)

    assert "Reference examples:" in fs_prompt
    assert "Example 1:" in fs_prompt
    assert "Example 2:" in fs_prompt
    assert "Example 3:" in fs_prompt
    assert "Example 4:" not in fs_prompt
    for required_fragment in ('"label"', '"confidence"', '"reason"', "legitimate", "phishing", "refund_request"):
        assert required_fragment in zs_prompt
        assert required_fragment in fs_prompt


def test_few_shot_excludes_current_case_by_id_and_text() -> None:
    df = load_dataset(SAMPLE_CSV)
    target_row = df.iloc[0]

    chosen = select_few_shot_examples(
        examples=df,
        n_examples=3,
        exclude_id=target_row["id"],
        exclude_text=target_row["text"],
    )
    assert all(ex["id"] != target_row["id"] for ex in chosen)
    assert all(ex["text"] != target_row["text"] for ex in chosen)

    # Even without exclude_id, matching case_text is excluded automatically.
    prompt = build_few_shot_prompt(target_row["text"], examples=df, n_examples=3)
    assert f'Example 1: "{target_row["text"]}"' not in prompt


def test_few_shot_selection_is_deterministic_and_balanced() -> None:
    df = load_dataset(SAMPLE_CSV)
    first = select_few_shot_examples(df, n_examples=3)
    second = select_few_shot_examples(df, n_examples=3)

    assert first == second
    assert [ex["label"] for ex in first] == ["legitimate", "phishing", "refund_request"]


def test_invalid_inputs_labels_and_insufficient_examples_raise_value_error() -> None:
    examples = _make_sample_examples()

    with pytest.raises(ValueError, match="case_text"):
        build_zero_shot_prompt("   ")

    with pytest.raises(ValueError, match="n_examples"):
        build_few_shot_prompt("Hello", examples=examples, n_examples=0)

    with pytest.raises(ValueError, match="n_examples"):
        build_few_shot_prompt("Hello", examples=examples, n_examples=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Not enough eligible examples"):
        build_few_shot_prompt("Hello", examples=examples, n_examples=5)

    bad_examples = [{"id": "bad_1", "text": "Hello", "label": "spam"}]
    with pytest.raises(ValueError, match="Invalid example label"):
        build_few_shot_prompt("Another message", examples=bad_examples, n_examples=1)


def test_classify_case_orchestrates_both_strategies_with_mocked_groq_client() -> None:
    sent_prompts: list[str] = []

    def fake_create(**kwargs: Any) -> Any:
        sent_prompts.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(
            model="llama-3.3-70b-versatile",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='{"label": "refund_request", "confidence": 0.91, "reason": "Duplicate charge"}'
                    )
                )
            ],
            usage=SimpleNamespace(prompt_tokens=40, completion_tokens=15, total_tokens=55),
        )

    fake_sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    client = GroqClient(GroqConfig(api_key="gsk_fake_test_key_123456"), client=fake_sdk)
    examples = _make_sample_examples()

    r_zs = classify_case("Please refund my charge.", client=client, strategy="zero_shot")
    r_fs = classify_case(
        "Please refund my charge.",
        client=client,
        strategy="few_shot",
        examples=examples,
        n_examples=3,
    )

    assert "Reference examples:" not in sent_prompts[0]
    assert "Reference examples:" in sent_prompts[1]
    assert isinstance(r_zs, ClassificationOutcome)
    assert r_zs.label == "refund_request"
    assert r_zs.confidence == 0.91
    assert r_zs.reason == "Duplicate charge"
    assert r_zs.model == "llama-3.3-70b-versatile"
    assert r_fs.token_usage is not None
    assert r_fs.raw_response.text.startswith("{")

    with pytest.raises(ValueError, match="Unknown strategy"):
        classify_case("Hi", client=client, strategy="chain_of_thought")

    with pytest.raises(ValueError, match="examples must be provided"):
        classify_case("Hi", client=client, strategy="few_shot")


def test_classify_case_propagates_parse_and_validation_errors() -> None:
    def make_client(content: str) -> GroqClient:
        fake_sdk = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_kw: SimpleNamespace(
                        model="llama-3.3-70b-versatile",
                        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                        usage=None,
                    )
                )
            )
        )
        return GroqClient(GroqConfig(api_key="gsk_fake_test_key_123456"), client=fake_sdk)

    with pytest.raises(ResponseParseError):
        classify_case("Hi", client=make_client("not json"), strategy="zero_shot")

    with pytest.raises(ResponseValidationError):
        classify_case(
            "Hi",
            client=make_client('{"label": "invalid", "confidence": 0.5, "reason": "bad"}'),
            strategy="zero_shot",
        )
