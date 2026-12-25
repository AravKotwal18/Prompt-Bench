"""Unit tests for PromptBench environment configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptbench.config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
    ConfigurationError,
    load_groq_config,
)


def test_load_groq_config_reads_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_1234567890abcdef")
    monkeypatch.setenv("GROQ_MODEL", "mixtral-8x7b-32768")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "15")

    cfg = load_groq_config()
    assert cfg.api_key == "gsk_test_1234567890abcdef"
    assert cfg.model == "mixtral-8x7b-32768"
    assert cfg.timeout_seconds == 15.0
    # API key must never appear in repr(cfg).
    assert "gsk_test_1234567890abcdef" not in repr(cfg)


def test_load_groq_config_reads_dotenv_and_defaults(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("GROQ_TIMEOUT_SECONDS", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_dotenv_secret_0001\n", encoding="utf-8")

    cfg = load_groq_config(env_path=env_file)
    assert cfg.api_key == "gsk_dotenv_secret_0001"
    assert cfg.model == DEFAULT_GROQ_MODEL
    assert cfg.timeout_seconds == DEFAULT_TIMEOUT_SECONDS


def test_load_groq_config_missing_key_raises_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("GROQ_MODEL=llama-3.3-70b-versatile\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        load_groq_config(env_path=empty_env)


def test_load_groq_config_rejects_invalid_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_1234567890abcdef")
    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "not_a_number")
    with pytest.raises(ConfigurationError, match="GROQ_TIMEOUT_SECONDS"):
        load_groq_config()

    monkeypatch.setenv("GROQ_TIMEOUT_SECONDS", "-5")
    with pytest.raises(ConfigurationError, match="greater than 0"):
        load_groq_config()
