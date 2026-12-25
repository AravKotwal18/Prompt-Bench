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
