import pandas as pd

from ai_text_detector.model import load_artifact
from ai_text_detector.predict import predict
from ai_text_detector.train import train


def test_training_and_prediction_round_trip(tmp_path):
    ai_text = [
        f"generated model response token pattern {index}" for index in range(20)
    ]
    human_text = [
        f"personal handwritten account natural voice {index}" for index in range(20)
    ]
    training_path = tmp_path / "training.csv"
    pd.DataFrame(
        {
            "Text": ai_text + human_text,
            "Class": ["AI"] * len(ai_text) + ["Human"] * len(human_text),
        }
    ).to_csv(training_path, index=False)

    model_path = tmp_path / "model.joblib"
    metrics_path = tmp_path / "metrics.json"
    metrics = train(
        data_path=training_path,
        model_path=model_path,
        metrics_path=metrics_path,
        max_features=100,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert 0 <= metrics["accuracy"] <= 1
    assert load_artifact(model_path)["training_rows"] == 40

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "clean_abstract": [
                "generated model response pattern",
                "personal natural handwritten account",
            ]
        }
    ).to_csv(input_path, index=False)

    result = predict(model_path, input_path, output_path)

    assert output_path.exists()
    assert result["predicted_class"].isin(["AI", "Human"]).all()
    assert result["probability_ai"].between(0, 1).all()
    assert result["probability_human"].between(0, 1).all()
