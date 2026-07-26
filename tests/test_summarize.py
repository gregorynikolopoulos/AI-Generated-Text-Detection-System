import pandas as pd
import pytest

from ai_text_detector.summarize import summarize_predictions, wilson_interval


def test_wilson_interval_contains_observed_proportion():
    lower, upper = wilson_interval(25, 100)

    assert lower < 0.25 < upper
    assert lower == pytest.approx(0.175452, abs=1e-6)
    assert upper == pytest.approx(0.343044, abs=1e-6)


def test_summarize_predictions(tmp_path):
    path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {"predicted_class": ["AI", "Human", "Human", "AI"]}
    ).to_csv(path, index=False)

    summary = summarize_predictions(path)

    assert summary["total"] == 4
    assert summary["predicted_ai"] == 2
    assert summary["predicted_human"] == 2
    assert summary["predicted_ai_share"] == 0.5
