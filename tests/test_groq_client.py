"""Unit tests for the PromptBench Groq API client wrapper (mocked, no live calls)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from groq import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

from promptbench.config import GroqConfig
from promptbench.groq_client import (
    GroqAuthError,
    GroqClient,
    GroqNetworkError,
    GroqRateLimitError,
    GroqResponseError,
    LLMResponse,
    TokenUsage,
    query_groq,
)


def _make_config() -> GroqConfig:
    return GroqConfig(
        api_key="gsk_fake_secret_key_for_tests_12345",
        model="llama-3.3-70b-versatile",
        timeout_seconds=12.0,
    )


def _make_fake_sdk_client(create_fn: Any) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_fn)))


def test_query_groq_returns_text_model_latency_and_usage() -> None:
    captured: dict[str, Any] = {}

    def fake_create(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return SimpleNamespace(
            model="llama-3.3-70b-versatile",
            choices=[SimpleNamespace(message=SimpleNamespace(content="  phishing  "))],
            usage=SimpleNamespace(prompt_tokens=18, completion_tokens=2, total_tokens=20),
        )

    resp = query_groq(
        prompt="Classify: Click http://bad.example now!",
        system_prompt="Return only one label.",
        config=_make_config(),
        client=_make_fake_sdk_client(fake_create),
    )

    assert isinstance(resp, LLMResponse)
    assert resp.text == "phishing"
    assert resp.model == "llama-3.3-70b-versatile"
    assert resp.latency_ms >= 0.0
    assert resp.token_usage == TokenUsage(prompt_tokens=18, completion_tokens=2, total_tokens=20)
    assert captured["timeout"] == 12.0
    assert captured["messages"][0]["role"] == "system"
    assert captured["messages"][1]["role"] == "user"


def test_generate_handles_missing_usage_metadata() -> None:
    def fake_create(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            model="llama-3.1-8b-instant",
            choices=[SimpleNamespace(message=SimpleNamespace(content="legitimate"))],
            usage=None,
        )

    client = GroqClient(_make_config(), client=_make_fake_sdk_client(fake_create))
    resp = client.generate("Where can I download my PDF receipt?", model="llama-3.1-8b-instant")
    assert resp.text == "legitimate"
    assert resp.model == "llama-3.1-8b-instant"
    assert resp.token_usage is None


def test_generate_rejects_blank_prompt() -> None:
    client = GroqClient(_make_config(), client=_make_fake_sdk_client(lambda **_kw: None))
    with pytest.raises(ValueError, match="non-empty"):
        client.generate("   ")


def test_generate_maps_auth_error_and_redacts_api_key() -> None:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    httpx_resp = httpx.Response(401, request=req)

    def raise_auth(**_kwargs: Any) -> Any:
        raise AuthenticationError(
            "Invalid key gsk_fake_secret_key_for_tests_12345",
            response=httpx_resp,
            body=None,
        )

    client = GroqClient(_make_config(), client=_make_fake_sdk_client(raise_auth))
    with pytest.raises(GroqAuthError) as exc_info:
        client.generate("Hello")
    assert "gsk_fake_secret_key_for_tests_12345" not in str(exc_info.value)


def test_generate_maps_rate_limit_error() -> None:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    httpx_resp = httpx.Response(429, request=req)

    def raise_rate_limit(**_kwargs: Any) -> Any:
        raise RateLimitError("Too many requests", response=httpx_resp, body=None)

    client = GroqClient(_make_config(), client=_make_fake_sdk_client(raise_rate_limit))
    with pytest.raises(GroqRateLimitError):
        client.generate("Hello")


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda req: APITimeoutError(request=req),
        lambda req: APIConnectionError(message="Network unreachable", request=req),
        lambda _req: TimeoutError("timed out"),
    ],
)
def test_generate_maps_timeout_and_network_errors(exc_factory: Any) -> None:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")

    def raise_net(**_kwargs: Any) -> Any:
        raise exc_factory(req)

    client = GroqClient(_make_config(), client=_make_fake_sdk_client(raise_net))
    with pytest.raises(GroqNetworkError):
        client.generate("Hello")


@pytest.mark.parametrize(
    "bad_completion",
    [
        SimpleNamespace(choices=[], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="   "))], usage=None),
    ],
)
def test_generate_rejects_malformed_or_empty_responses(bad_completion: Any) -> None:
    client = GroqClient(_make_config(), client=_make_fake_sdk_client(lambda **_kw: bad_completion))
    with pytest.raises(GroqResponseError):
        client.generate("Hello")
