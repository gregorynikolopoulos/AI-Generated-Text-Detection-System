"""Baseline model definition and model artifact helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline(
    max_features: int = 5_000, random_state: int = 42
) -> Pipeline:
    """Build the reproducible TF-IDF and Logistic Regression baseline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=max_features,
                    ngram_range=(1, 2),
                    lowercase=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(max_iter=1_000, random_state=random_state),
            ),
        ]
    )


def save_artifact(
    path: str | Path,
    pipeline: Pipeline,
    metrics: dict[str, Any],
    training_rows: int,
) -> None:
    """Save the trained pipeline with minimal provenance metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "schema_version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "training_rows": training_rows,
            "metrics": metrics,
            "pipeline": pipeline,
        },
        target,
    )


def load_artifact(path: str | Path) -> dict[str, Any]:
    """Load and validate a model artifact created by this project."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("schema_version") != 1:
        raise ValueError("Unsupported or invalid model artifact")
    if "pipeline" not in artifact:
        raise ValueError("Model artifact does not contain a pipeline")
    return artifact
