"""Configuration loading for PromptBench."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_TIMEOUT_SECONDS = 30.0


class ConfigurationError(ValueError):
    """Raised when required environment configuration is missing or invalid."""


@dataclass(frozen=True)
class GroqConfig:
    """Validated settings for the Groq API client."""

    api_key: str = field(repr=False)
    model: str = DEFAULT_GROQ_MODEL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


def load_groq_config(
    env_path: str | Path | None = None,
    model: str | None = None,
    timeout_seconds: float | None = None,
) -> GroqConfig:
    """Load Groq settings from environment variables and/or a ``.env`` file.

    Precedence:
    - Explicit function arguments override environment variables.
    - Environment variables override defaults.
    """
    if env_path is not None:
        load_dotenv(dotenv_path=Path(env_path), override=False)
    else:
        discovered = find_dotenv(usecwd=True)
        if discovered:
            load_dotenv(dotenv_path=discovered, override=False)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ConfigurationError(
            "Missing GROQ_API_KEY. Set it in your environment or .env file."
        )

    resolved_model = (model or os.getenv("GROQ_MODEL", "")).strip() or DEFAULT_GROQ_MODEL

    if timeout_seconds is not None:
        resolved_timeout = float(timeout_seconds)
    else:
        raw_timeout = os.getenv("GROQ_TIMEOUT_SECONDS", "").strip()
        if raw_timeout:
            try:
                resolved_timeout = float(raw_timeout)
            except ValueError as exc:
                raise ConfigurationError(
                    "GROQ_TIMEOUT_SECONDS must be a positive number."
                ) from exc
        else:
            resolved_timeout = DEFAULT_TIMEOUT_SECONDS

    if resolved_timeout <= 0:
        raise ConfigurationError("timeout_seconds must be greater than 0.")

    return GroqConfig(
        api_key=api_key,
        model=resolved_model,
        timeout_seconds=resolved_timeout,
    )
