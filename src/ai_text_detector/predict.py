"""Generate document-level predictions from a saved baseline model."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ai_text_detector.data import load_unlabeled_data
from ai_text_detector.model import load_artifact


def predict(
    model_path: Path,
    input_path: Path,
    output_path: Path,
    text_column: str = "clean_abstract",
) -> pd.DataFrame:
    """Predict labels and class probabilities for an input CSV."""
    artifact = load_artifact(model_path)
    pipeline = artifact["pipeline"]
    frame = load_unlabeled_data(input_path, text_column=text_column)
    text = frame[text_column].astype(str)

    labels = pipeline.predict(text)
    probabilities = pipeline.predict_proba(text)
    class_indices = {label: index for index, label in enumerate(pipeline.classes_)}

    result = frame.copy()
    result["predicted_class"] = labels
    result["probability_ai"] = probabilities[:, class_indices["AI"]]
    result["probability_human"] = probabilities[:, class_indices["Human"]]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify text using a trained AI-text detection baseline."
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="clean_abstract")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = predict(
        model_path=args.model,
        input_path=args.input,
        output_path=args.output,
        text_column=args.text_column,
    )
    ai_share = result["predicted_class"].eq("AI").mean()
    print(
        f"Wrote {len(result)} predictions to {args.output}; "
        f"{ai_share:.2%} predicted AI"
    )


if __name__ == "__main__":
    main()
