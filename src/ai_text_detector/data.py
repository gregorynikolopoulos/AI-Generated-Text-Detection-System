"""Data loading and validation helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_labeled_data(path: str | Path) -> tuple[pd.Series, pd.Series]:
    """Load labeled text after validating the expected schema."""
    frame = pd.read_csv(path)
    required = {"Text", "Class"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Training data is missing columns: {sorted(missing)}")

    clean = frame.loc[:, ["Text", "Class"]].dropna()
    clean["Text"] = clean["Text"].astype(str).str.strip()
    clean = clean[clean["Text"].ne("")]

    allowed_labels = {"AI", "Human"}
    unexpected = set(clean["Class"].unique()).difference(allowed_labels)
    if unexpected:
        raise ValueError(f"Unexpected class labels: {sorted(unexpected)}")
    if set(clean["Class"].unique()) != allowed_labels:
        raise ValueError("Training data must contain both 'AI' and 'Human' labels")

    return clean["Text"], clean["Class"]


def load_unlabeled_data(
    path: str | Path, text_column: str = "clean_abstract"
) -> pd.DataFrame:
    """Load prediction data and verify that the text column is usable."""
    frame = pd.read_csv(path)
    if text_column not in frame.columns:
        raise ValueError(f"Prediction data is missing column: {text_column!r}")
    if frame[text_column].isna().any():
        raise ValueError(f"Prediction column {text_column!r} contains missing values")
    if frame[text_column].astype(str).str.strip().eq("").any():
        raise ValueError(f"Prediction column {text_column!r} contains empty text")
    return frame
