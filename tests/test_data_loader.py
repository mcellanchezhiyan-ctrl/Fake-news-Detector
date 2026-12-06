"""Tests for dataset loading, validation, and cleaning."""

import pandas as pd
import pytest

from src.data_loader import (
    DatasetError,
    compute_dataset_statistics,
    load_dataset,
    normalize_label,
    validate_and_clean_dataframe,
)


def test_normalize_label_variants():
    assert normalize_label("REAL") == "REAL"
    assert normalize_label("true") == "REAL"
    assert normalize_label(1) == "REAL"
    assert normalize_label("FAKE") == "FAKE"
    assert normalize_label("False") == "FAKE"
    assert normalize_label(0) == "FAKE"

    with pytest.raises(DatasetError):
        normalize_label("UNKNOWN")


def test_validate_and_clean_dataframe_dedup_and_missing():
    df = pd.DataFrame(
        {
            "title": ["Headline A", "Headline A", "Headline B", ""],
            "text": ["Body A", "Body A", None, ""],
            "label": ["true", "1", "fake", "real"],
        }
    )
    cleaned, report = validate_and_clean_dataframe(df)
    assert len(cleaned) == 2
    assert report["duplicates_removed"] == 1
    assert report["empty_text_removed"] == 1
    assert set(cleaned["label"]) == {"REAL", "FAKE"}


def test_validate_missing_required_columns_raises():
    df = pd.DataFrame({"foo": ["bar"], "baz": [1]})
    with pytest.raises(DatasetError):
        validate_and_clean_dataframe(df)


def test_load_dataset_missing_file_raises(tmp_path):
    with pytest.raises(DatasetError):
        load_dataset(dataset_path=tmp_path / "does_not_exist.csv")


def test_compute_dataset_statistics(tmp_path):
    csv_path = tmp_path / "sample.csv"
    pd.DataFrame(
        {
            "title": ["T1", "T2", "T3"],
            "text": ["First real article text", "Second fake article text", "Third real article text"],
            "label": ["REAL", "FAKE", "REAL"],
        }
    ).to_csv(csv_path, index=False)

    df, stats = load_dataset(dataset_path=csv_path)
    assert stats["total_samples"] == 3
    assert stats["class_counts"] == {"REAL": 2, "FAKE": 1}
    assert stats["word_count_stats"]["min"] >= 1

