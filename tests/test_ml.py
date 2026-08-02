"""
Unit tests for dataset preparation utilities used by the TensorFlow
domain classifier training pipeline.
"""
import pandas as pd

from src.ml.dataset_prep import get_label_list, split_dataset, _bootstrap_dataframe


def test_bootstrap_dataframe_has_text_and_label_columns():
    df = _bootstrap_dataframe()
    assert {"text", "label"}.issubset(df.columns)
    assert len(df) > 0


def test_get_label_list_returns_sorted_unique_labels():
    df = pd.DataFrame({
        "text": ["a", "b", "c"],
        "label": ["Robotics", "AI", "AI"],
    })
    labels = get_label_list(df)
    assert labels == ["AI", "Robotics"]


def test_split_dataset_respects_test_size():
    df = _bootstrap_dataframe()
    train_df, test_df = split_dataset(df, test_size=0.25)
    assert len(train_df) + len(test_df) == len(df)
    assert len(test_df) > 0
