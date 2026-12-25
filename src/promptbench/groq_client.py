"""Reusable Groq API client wrapper for PromptBench."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from promptbench.config import GroqConfig, load_groq_config

_SECRET_PATTERN = re.compile(r"\bgsk_[A-Za-z0-9]{10,}\b")
_BEARER_PATTERN = re.compile(r"\b(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)


class GroqClientError(RuntimeError):
    """Base error raised when a Groq API call fails."""


class GroqAuthError(GroqClientError):
    """Raised when Groq authentication or permissions fail."""


class GroqRateLimitError(GroqClientError):
    """Raised when Groq rate limits or quotas are exceeded."""


class GroqNetworkError(GroqClientError):
    """Raised when a Groq request times out or encounters a network failure."""


class GroqResponseError(GroqClientError):
    """Raised when Groq returns a malformed or empty completion."""


@dataclass(frozen=True)
class TokenUsage:
    """Token counts returned by the Groq completion API, when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response returned by ``GroqClient.generate``."""

    text: str
    model: str
    latency_ms: float
    token_usage: TokenUsage | None = None


def _sanitize_error_message(exc: Exception, api_key: str) -> str:
    raw = str(exc)
    if api_key:
        raw = raw.replace(api_key, "[REDACTED]")
    raw = _SECRET_PATTERN.sub("[REDACTED_KEY]", raw)
    raw = _BEARER_PATTERN.sub(r"\1[REDACTED_TOKEN]", raw)
    return raw


class GroqClient:
    """Thin, testable wrapper around the official Groq Python SDK."""

    def __init__(self, config: GroqConfig, client: Any | None = None) -> None:
        self.config = config
        self._client = (
            client
            if client is not None
            else Groq(api_key=config.api_key, timeout=config.timeout_seconds)
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> LLMResponse:
        """Send a prompt to Groq and return text, model, latency, and token usage."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        resolved_model = (model or self.config.model).strip()
        if not resolved_model:
            raise ValueError("model must not be empty")

        messages: list[dict[str, str]] = []
        if system_prompt and system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})

        start = time.perf_counter()
        try:
            completion = self._client.chat.completions.create(
                model=resolved_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=self.config.timeout_seconds,
            )
        except AuthenticationError as exc:
            raise GroqAuthError(
                f"Groq authentication failed: {_sanitize_error_message(exc, self.config.api_key)}"
            ) from None
        except RateLimitError as exc:
            raise GroqRateLimitError(
                f"Groq rate limit exceeded: {_sanitize_error_message(exc, self.config.api_key)}"
            ) from None
        except (APITimeoutError, APIConnectionError, TimeoutError, ConnectionError) as exc:
            raise GroqNetworkError(
                f"Groq network or timeout error: {_sanitize_error_message(exc, self.config.api_key)}"
            ) from None
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            safe = _sanitize_error_message(exc, self.config.api_key)
            if status in (401, 403):
                raise GroqAuthError(f"Groq authentication failed: {safe}") from None
            if status == 429:
                raise GroqRateLimitError(f"Groq rate limit exceeded: {safe}") from None
            raise GroqClientError(f"Groq API error (status {status}): {safe}") from None
        except Exception as exc:
            raise GroqClientError(
                f"Unexpected Groq client error: {_sanitize_error_message(exc, self.config.api_key)}"
            ) from None

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        choices = getattr(completion, "choices", None)
        if not choices or not isinstance(choices, (list, tuple)):
            raise GroqResponseError("Groq returned no completion choices.")

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise GroqResponseError("Groq returned an empty or non-text message.")

        raw_usage = getattr(completion, "usage", None)
        token_usage: TokenUsage | None = None
        if raw_usage is not None:
            token_usage = TokenUsage(
                prompt_tokens=getattr(raw_usage, "prompt_tokens", None),
                completion_tokens=getattr(raw_usage, "completion_tokens", None),
                total_tokens=getattr(raw_usage, "total_tokens", None),
            )

        returned_model = getattr(completion, "model", None) or resolved_model
        return LLMResponse(
            text=content.strip(),
            model=str(returned_model),
            latency_ms=latency_ms,
            token_usage=token_usage,
        )


def query_groq(
    prompt: str,
    config: GroqConfig | None = None,
    client: Any | None = None,
    system_prompt: str | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 256,
) -> LLMResponse:
    """Convenience function to send a single prompt using ``GroqClient``."""
    resolved_config = config if config is not None else load_groq_config()
    wrapper = GroqClient(config=resolved_config, client=client)
    return wrapper.generate(
        prompt=prompt,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
