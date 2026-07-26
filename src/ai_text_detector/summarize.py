"""Summarize aggregate prediction rates and sampling uncertainty."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def wilson_interval(
    successes: int, trials: int, confidence_z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between zero and trials")

    proportion = successes / trials
    denominator = 1 + confidence_z**2 / trials
    center = (proportion + confidence_z**2 / (2 * trials)) / denominator
    margin = (
        confidence_z
        * math.sqrt(
            (proportion * (1 - proportion) + confidence_z**2 / (4 * trials))
            / trials
        )
        / denominator
    )
    return center - margin, center + margin


def summarize_predictions(path: Path) -> dict[str, object]:
    """Summarize predictions written by the prediction command."""
    frame = pd.read_csv(path)
    if "predicted_class" not in frame.columns:
        raise ValueError(f"{path} does not contain a 'predicted_class' column")
    unexpected = set(frame["predicted_class"].unique()).difference({"AI", "Human"})
    if unexpected:
        raise ValueError(f"Unexpected predicted labels: {sorted(unexpected)}")

    total = len(frame)
    ai_count = int(frame["predicted_class"].eq("AI").sum())
    lower, upper = wilson_interval(ai_count, total)
    return {
        "prediction_file": str(path),
        "total": total,
        "predicted_ai": ai_count,
        "predicted_human": total - ai_count,
        "predicted_ai_share": ai_count / total,
        "wilson_95_lower": lower,
        "wilson_95_upper": upper,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize aggregate AI-text predictions."
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Prediction CSV; repeat the option for multiple files.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = {
        "method": "AI share with two-sided 95% Wilson score interval",
        "datasets": [summarize_predictions(path) for path in args.input],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote summaries for {len(args.input)} datasets to {args.output}")


if __name__ == "__main__":
    main()
