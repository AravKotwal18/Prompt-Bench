"""Dataset loading and validation utilities for PromptBench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = ("id", "text", "label")
VALID_LABELS: frozenset[str] = frozenset({"legitimate", "phishing", "refund_request"})


class DatasetValidationError(ValueError):
    """Raised when a benchmark dataset fails schema or data quality checks."""


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a labeled CSV dataset for PromptBench.

    Validates:
    - File exists and is non-empty.
    - Required columns (``id``, ``text``, ``label``) are present.
    - No missing or whitespace-only values in required columns.
    - All ``id`` values are unique.
    - All ``label`` values belong to ``VALID_LABELS``.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=True)
    except pd.errors.EmptyDataError as exc:
        raise DatasetValidationError(f"Dataset file is empty: {path}") from exc

    if df.empty:
        raise DatasetValidationError("Dataset contains 0 rows.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}"
        )

    for col in REQUIRED_COLUMNS:
        if df[col].isna().any():
            raise DatasetValidationError(f"Column '{col}' contains missing (NaN) values.")
        stripped = df[col].str.strip()
        if (stripped == "").any():
            raise DatasetValidationError(f"Column '{col}' contains blank values.")
        df[col] = stripped

    if df["id"].duplicated().any():
        dupes = sorted(df.loc[df["id"].duplicated(), "id"].unique().tolist())
        raise DatasetValidationError(f"Duplicate id value(s) found: {', '.join(dupes)}")

    invalid_labels = sorted(set(df["label"].unique()) - VALID_LABELS)
    if invalid_labels:
        raise DatasetValidationError(
            f"Invalid label(s): {', '.join(invalid_labels)}. "
            f"Allowed: {', '.join(sorted(VALID_LABELS))}"
        )

    return df.reset_index(drop=True)


def summarize_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return total row count and per-label counts for a validated dataset."""
    counts = {label: int((df["label"] == label).sum()) for label in sorted(VALID_LABELS)}
    return {
        "total_rows": int(len(df)),
        "label_counts": counts,
    }


def split_reference_and_eval(
    df: pd.DataFrame,
    reference_per_class: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split a dataset into balanced reference and evaluation sets.

    Preserves representation of every class in both splits and guarantees zero
    overlapping IDs.
    """
    if (
        isinstance(reference_per_class, bool)
        or not isinstance(reference_per_class, int)
        or reference_per_class < 1
    ):
        raise ValueError("reference_per_class must be a positive integer.")

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DatasetValidationError("Dataset must be a non-empty pandas DataFrame.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DatasetValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}"
        )

    cleaned = df.copy()
    for col in REQUIRED_COLUMNS:
        if cleaned[col].isna().any():
            raise DatasetValidationError(f"Column '{col}' contains missing (NaN) values.")
        cleaned[col] = cleaned[col].astype(str).str.strip()
        if (cleaned[col] == "").any():
            raise DatasetValidationError(f"Column '{col}' contains blank values.")

    if cleaned["id"].duplicated().any():
        dupes = sorted(cleaned.loc[cleaned["id"].duplicated(), "id"].unique().tolist())
        raise DatasetValidationError(f"Duplicate id value(s) found: {', '.join(dupes)}")

    invalid_labels = sorted(set(cleaned["label"].unique()) - VALID_LABELS)
    if invalid_labels:
        raise DatasetValidationError(
            f"Invalid label(s): {', '.join(invalid_labels)}. "
            f"Allowed: {', '.join(sorted(VALID_LABELS))}"
        )

    ref_parts: list[pd.DataFrame] = []
    eval_parts: list[pd.DataFrame] = []

    for label in sorted(VALID_LABELS):
        class_rows = cleaned.loc[cleaned["label"] == label]
        if len(class_rows) < reference_per_class + 1:
            raise DatasetValidationError(
                f"Label '{label}' has {len(class_rows)} row(s); need at least "
                f"{reference_per_class + 1} to populate both reference and evaluation sets."
            )
        ref_parts.append(class_rows.iloc[:reference_per_class])
        eval_parts.append(class_rows.iloc[reference_per_class:])

    reference_df = pd.concat(ref_parts, ignore_index=True)
    eval_df = pd.concat(eval_parts, ignore_index=True)
    return reference_df, eval_df
