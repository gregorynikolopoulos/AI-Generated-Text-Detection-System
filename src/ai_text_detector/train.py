"""Train and evaluate the reproducible TF-IDF baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from ai_text_detector.data import load_labeled_data
from ai_text_detector.model import build_pipeline, save_artifact


def train(
    data_path: Path,
    model_path: Path,
    metrics_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 5_000,
) -> dict[str, object]:
    """Train, evaluate, and persist the baseline model."""
    text, labels = load_labeled_data(data_path)
    train_text, validation_text, train_labels, validation_labels = (
        train_test_split(
            text,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
    )

    evaluation_pipeline = build_pipeline(
        max_features=max_features, random_state=random_state
    )
    evaluation_pipeline.fit(train_text, train_labels)
    predictions = evaluation_pipeline.predict(validation_text)

    metrics: dict[str, object] = {
        "data_path": str(data_path),
        "total_rows": len(text),
        "training_rows": len(train_text),
        "validation_rows": len(validation_text),
        "test_size": test_size,
        "random_state": random_state,
        "max_features": max_features,
        "accuracy": accuracy_score(validation_labels, predictions),
        "f1_ai": f1_score(validation_labels, predictions, pos_label="AI"),
        "classification_report": classification_report(
            validation_labels,
            predictions,
            labels=["AI", "Human"],
            output_dict=True,
            zero_division=0,
        ),
    }

    final_pipeline = build_pipeline(
        max_features=max_features, random_state=random_state
    )
    final_pipeline.fit(text, labels)
    save_artifact(model_path, final_pipeline, metrics, training_rows=len(text))

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the TF-IDF AI-text detection baseline."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/ai_hum_text.csv"),
        help="Labeled CSV containing Text and Class columns.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("artifacts/tfidf_logistic.joblib"),
        help="Destination for the trained model artifact.",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("reports/baseline_validation.json"),
        help="Destination for validation metrics.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--max-features", type=int, default=5_000)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metrics = train(
        data_path=args.data,
        model_path=args.model,
        metrics_path=args.metrics,
        test_size=args.test_size,
        random_state=args.random_state,
        max_features=args.max_features,
    )
    print(
        "Training complete: "
        f"accuracy={metrics['accuracy']:.4f}, "
        f"AI F1={metrics['f1_ai']:.4f}"
    )


if __name__ == "__main__":
    main()
