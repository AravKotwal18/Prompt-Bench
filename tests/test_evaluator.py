"""Unit tests for the PromptBench evaluation engine and classification metrics."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest
from groq import RateLimitError

from promptbench.config import GroqConfig
from promptbench.dataset import DatasetValidationError
from promptbench.evaluator import (
    LABEL_ORDER,
    compute_classification_metrics,
    compute_confusion_matrix,
    evaluate_dataset,
)
from promptbench.groq_client import GroqClient


def _make_df(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["id", "text", "label"])


def _make_client_from_outcomes(responses: list[Any]) -> GroqClient:
    queue = iter(responses)

    def fake_create(**_kwargs: Any) -> Any:
        item = next(queue)
        if isinstance(item, Exception):
            raise item
        return item

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    return GroqClient(
        GroqConfig(api_key="gsk_fake_eval_key_123456", model="llama-3.3-70b-versatile"),
        client=sdk,
    )


def _ok_completion(label: str, conf: float = 0.9, tokens: tuple[int, int, int] = (10, 5, 15)) -> Any:
    payload = json.dumps({"label": label, "confidence": conf, "reason": f"Matched {label}"})
    return SimpleNamespace(
        model="llama-3.3-70b-versatile",
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
        usage=SimpleNamespace(
            prompt_tokens=tokens[0],
            completion_tokens=tokens[1],
            total_tokens=tokens[2],
        ),
    )


# --- 1. Pure Metric Calculations ---


def test_metrics_perfect_predictions() -> None:
    actuals = ["legitimate", "phishing", "refund_request", "legitimate"]
    preds = ["legitimate", "phishing", "refund_request", "legitimate"]
    res = compute_classification_metrics(actuals, preds)

    assert res["accuracy"] == pytest.approx(1.0)
    assert res["macro_precision"] == pytest.approx(1.0)
    assert res["macro_recall"] == pytest.approx(1.0)
    assert res["macro_f1"] == pytest.approx(1.0)
    assert res["weighted_f1"] == pytest.approx(1.0)
    assert res["confusion_matrix"] == [
        [2, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_metrics_completely_incorrect_predictions() -> None:
    actuals = ["legitimate", "phishing", "refund_request"]
    preds = ["phishing", "refund_request", "legitimate"]
    res = compute_classification_metrics(actuals, preds)

    assert res["accuracy"] == pytest.approx(0.0)
    assert res["macro_precision"] == pytest.approx(0.0)
    assert res["macro_recall"] == pytest.approx(0.0)
    assert res["macro_f1"] == pytest.approx(0.0)
    assert res["weighted_f1"] == pytest.approx(0.0)


def test_metrics_mixed_predictions_macro_weighted_and_confusion_orientation() -> None:
    # Actuals: 2 legitimate, 1 phishing, 1 refund_request
    # Preds:   legitimate->legitimate, legitimate->phishing, phishing->phishing, refund_request->refund_request
    actuals = ["legitimate", "legitimate", "phishing", "refund_request"]
    preds = ["legitimate", "phishing", "phishing", "refund_request"]
    res = compute_classification_metrics(actuals, preds)

    # Accuracy = 3/4 = 0.75
    assert res["accuracy"] == pytest.approx(0.75)

    # Confusion matrix: rows=actual, cols=predicted
    # Row 0 (legitimate): [1, 1, 0]
    # Row 1 (phishing):   [0, 1, 0]
    # Row 2 (refund_req): [0, 0, 1]
    assert res["confusion_matrix"] == [
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]

    legit = res["per_class"]["legitimate"]
    assert (legit.tp, legit.fp, legit.fn, legit.support) == (1, 0, 1, 2)
    assert legit.precision == pytest.approx(1.0)
    assert legit.recall == pytest.approx(0.5)
    assert legit.f1 == pytest.approx(2 / 3)

    phish = res["per_class"]["phishing"]
    assert (phish.tp, phish.fp, phish.fn, phish.support) == (1, 1, 0, 1)
    assert phish.precision == pytest.approx(0.5)
    assert phish.recall == pytest.approx(1.0)
    assert phish.f1 == pytest.approx(2 / 3)

    refund = res["per_class"]["refund_request"]
    assert (refund.tp, refund.fp, refund.fn, refund.support) == (1, 0, 0, 1)
    assert refund.f1 == pytest.approx(1.0)

    # Macro F1 = (2/3 + 2/3 + 1.0) / 3 = 7/9
    assert res["macro_f1"] == pytest.approx(7 / 9)
    # Weighted F1 = (2*(2/3) + 1*(2/3) + 1*1.0) / 4 = 3/4 = 0.75
    assert res["weighted_f1"] == pytest.approx(0.75)


def test_metrics_zero_division_returns_zero() -> None:
    res = compute_classification_metrics([], [])
    assert res["accuracy"] == 0.0
    assert res["macro_precision"] == 0.0
    assert res["weighted_f1"] == 0.0
    assert compute_confusion_matrix([], []) == [[0, 0, 0], [0, 0, 0], [0, 0, 0]]


# --- 2. Evaluation Engine & Leakage Prevention ---


def test_evaluate_dataset_zero_shot_and_few_shot_with_reference_separation() -> None:
    eval_df = _make_df(
        [
            ("eval_1", "Download my PDF receipt?", "legitimate"),
            ("eval_2", "Click http://bad.example for PIN!", "phishing"),
            ("eval_3", "Refund duplicate $25 charge.", "refund_request"),
        ]
    )
    ref_df = _make_df(
        [
            ("ref_1", "How do I enable 2FA?", "legitimate"),
            ("ref_2", "Reply with OTP code now.", "phishing"),
            ("ref_3", "I want a refund for damaged item.", "refund_request"),
        ]
    )

    client_zs = _make_client_from_outcomes(
        [_ok_completion("legitimate"), _ok_completion("phishing"), _ok_completion("refund_request")]
    )
    res_zs = evaluate_dataset(eval_df, client=client_zs, strategy="zero_shot")
    assert res_zs.strategy == "zero_shot"
    assert res_zs.total_cases == 3
    assert res_zs.successful_predictions == 3
    assert res_zs.failed_predictions == 0
    assert res_zs.failure_rate == 0.0
    assert res_zs.accuracy == pytest.approx(1.0)
    assert res_zs.stats.total_tokens == 45
    assert res_zs.stats.cases_with_usage == 3
    assert res_zs.stats.average_latency_ms >= 0.0

    # Few-shot requires separate reference_df
    with pytest.raises(ValueError, match="reference_df"):
        evaluate_dataset(eval_df, client=client_zs, strategy="few_shot")

    client_fs = _make_client_from_outcomes(
        [_ok_completion("legitimate"), _ok_completion("phishing"), _ok_completion("refund_request")]
    )
    res_fs = evaluate_dataset(
        eval_df, client=client_fs, strategy="few_shot", reference_df=ref_df, n_examples=3
    )
    assert res_fs.strategy == "few_shot"
    assert res_fs.accuracy == pytest.approx(1.0)
    assert res_fs.labels == LABEL_ORDER


def test_evaluate_dataset_rejects_empty_duplicates_overlap_and_bad_labels() -> None:
    client = _make_client_from_outcomes([])
    valid_eval = _make_df([("c1", "Msg", "legitimate")])

    with pytest.raises(DatasetValidationError):
        evaluate_dataset(_make_df([]), client=client)

    with pytest.raises(DatasetValidationError, match="duplicate"):
        evaluate_dataset(_make_df([("c1", "A", "legitimate"), ("c1", "B", "phishing")]), client=client)

    with pytest.raises(DatasetValidationError, match="invalid label"):
        evaluate_dataset(_make_df([("c1", "A", "spam")]), client=client)

    overlapping_ref = _make_df(
        [
            ("c1", "Ref 1", "legitimate"),
            ("r2", "Ref 2", "phishing"),
            ("r3", "Ref 3", "refund_request"),
        ]
    )
    with pytest.raises(DatasetValidationError, match="overlapping"):
        evaluate_dataset(valid_eval, client=client, strategy="few_shot", reference_df=overlapping_ref)


def test_evaluate_dataset_tracks_api_and_parse_failures_without_poisoning_metrics() -> None:
    eval_df = _make_df(
        [
            ("e1", "Receipt please", "legitimate"),
            ("e2", "Click phishing link", "phishing"),
            ("e3", "Refund duplicate charge", "refund_request"),
            ("e4", "Another receipt", "legitimate"),
        ]
    )
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    rate_err = RateLimitError("Too many requests gsk_fake_eval_key_123456", response=httpx.Response(429, request=req), body=None)
    malformed_json = SimpleNamespace(
        model="llama-3.3-70b-versatile",
        choices=[SimpleNamespace(message=SimpleNamespace(content="not valid json"))],
        usage=None,
    )

    client = _make_client_from_outcomes(
        [
            _ok_completion("legitimate", tokens=(10, 5, 15)),
            rate_err,
            malformed_json,
            _ok_completion("legitimate", tokens=(12, 4, 16)),
        ]
    )
    res = evaluate_dataset(eval_df, client=client, strategy="zero_shot")

    assert res.total_cases == 4
    assert res.successful_predictions == 2
    assert res.failed_predictions == 2
    assert res.failure_rate == pytest.approx(0.5)
    # Metrics computed ONLY over the 2 successful predictions (both legitimate -> legitimate)
    assert res.accuracy == pytest.approx(1.0)
    assert res.stats.total_tokens == 31
    assert res.stats.cases_with_usage == 2

    failed_e2 = res.cases[1]
    assert failed_e2.success is False
    assert failed_e2.predicted_label is None
    assert failed_e2.error_category == "rate_limit"
    assert "gsk_fake_eval_key_123456" not in (failed_e2.error_message or "")

    failed_e3 = res.cases[2]
    assert failed_e3.success is False
    assert failed_e3.error_category == "parse_error"
