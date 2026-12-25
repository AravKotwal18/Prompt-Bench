"""Unit tests for PromptBench dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptbench.dataset import (
    VALID_LABELS,
    DatasetValidationError,
    load_dataset,
    summarize_dataset,
)

SAMPLE_CSV = Path(__file__).resolve().parents[1] / "data" / "sample_cases.csv"


def test_load_sample_dataset_is_valid_and_balanced() -> None:
    df = load_dataset(SAMPLE_CSV)
    summary = summarize_dataset(df)

    assert summary["total_rows"] == 60
    assert set(df["label"].unique()) == VALID_LABELS
    assert summary["label_counts"] == {
        "legitimate": 20,
        "phishing": 20,
        "refund_request": 20,
    }
    assert df["id"].is_unique


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "does_not_exist.csv")


def test_empty_file_raises_validation_error(tmp_path: Path) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="empty"):
        load_dataset(empty)


def test_missing_required_column_raises_validation_error(tmp_path: Path) -> None:
    bad = tmp_path / "missing_col.csv"
    bad.write_text("id,text\ncase_1,Hello\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Missing required column"):
        load_dataset(bad)


def test_missing_or_blank_value_raises_validation_error(tmp_path: Path) -> None:
    bad_nan = tmp_path / "nan.csv"
    bad_nan.write_text("id,text,label\ncase_1,,legitimate\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="missing"):
        load_dataset(bad_nan)

    bad_blank = tmp_path / "blank.csv"
    bad_blank.write_text('id,text,label\ncase_1,"   ",legitimate\n', encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="blank"):
        load_dataset(bad_blank)


def test_duplicate_ids_raise_validation_error(tmp_path: Path) -> None:
    bad = tmp_path / "dupes.csv"
    bad.write_text(
        "id,text,label\ncase_1,Msg A,legitimate\ncase_1,Msg B,phishing\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError, match="Duplicate id"):
        load_dataset(bad)


def test_invalid_label_raises_validation_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad_label.csv"
    bad.write_text("id,text,label\ncase_1,Msg A,spam\n", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Invalid label"):
        load_dataset(bad)
