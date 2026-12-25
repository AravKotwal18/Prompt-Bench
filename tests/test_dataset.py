"""Unit tests for PromptBench dataset loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptbench.dataset import (
    VALID_LABELS,
    DatasetValidationError,
    load_dataset,
    split_reference_and_eval,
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


def test_split_reference_and_eval_is_stratified_deterministic_and_disjoint() -> None:
    df = load_dataset(SAMPLE_CSV)
    ref_1, eval_1 = split_reference_and_eval(df, reference_per_class=5)
    ref_2, eval_2 = split_reference_and_eval(df, reference_per_class=5)

    assert ref_1.equals(ref_2)
    assert eval_1.equals(eval_2)
    assert summarize_dataset(ref_1) == {
        "total_rows": 15,
        "label_counts": {"legitimate": 5, "phishing": 5, "refund_request": 5},
    }
    assert summarize_dataset(eval_1) == {
        "total_rows": 45,
        "label_counts": {"legitimate": 15, "phishing": 15, "refund_request": 15},
    }
    assert set(ref_1["id"]).isdisjoint(set(eval_1["id"]))


def test_split_reference_and_eval_rejects_invalid_sizes_and_insufficient_rows() -> None:
    df = load_dataset(SAMPLE_CSV)

    with pytest.raises(ValueError, match="positive integer"):
        split_reference_and_eval(df, reference_per_class=0)

    with pytest.raises(ValueError, match="positive integer"):
        split_reference_and_eval(df, reference_per_class=True)  # type: ignore[arg-type]

    # Sample CSV has 20 rows per class, so 20 leaves 0 eval rows -> must fail.
    with pytest.raises(DatasetValidationError, match="need at least 21"):
        split_reference_and_eval(df, reference_per_class=20)
