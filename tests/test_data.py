import pandas as pd
import pytest

from ai_text_detector.data import load_labeled_data, load_unlabeled_data


def test_load_labeled_data_accepts_expected_schema(tmp_path):
    path = tmp_path / "training.csv"
    pd.DataFrame(
        {"Text": ["generated sample", "human sample"], "Class": ["AI", "Human"]}
    ).to_csv(path, index=False)

    text, labels = load_labeled_data(path)

    assert text.tolist() == ["generated sample", "human sample"]
    assert labels.tolist() == ["AI", "Human"]


def test_load_labeled_data_rejects_unknown_label(tmp_path):
    path = tmp_path / "training.csv"
    pd.DataFrame(
        {"Text": ["one", "two"], "Class": ["AI", "Unknown"]}
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Unexpected class labels"):
        load_labeled_data(path)


def test_load_unlabeled_data_requires_text_column(tmp_path):
    path = tmp_path / "prediction.csv"
    pd.DataFrame({"wrong_column": ["sample"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing column"):
        load_unlabeled_data(path)
