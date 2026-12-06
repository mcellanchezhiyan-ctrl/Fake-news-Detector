"""Tests for TF-IDF feature extraction, model training, and persistence."""

import pandas as pd

from src.feature_extraction import fit_transform_tfidf
from src.predict import load_model
from src.train import train_and_evaluate


def test_tfidf_fit_transform_no_leakage():
    train_texts = [
        "official economic report parliament budget",
        "central bank interest rate announcement",
        "shocking miracle cure secret conspiracy",
        "aliens control government secret plot",
    ]
    test_texts = ["official central bank report", "unseenwordxyz"]
    vec, X_train, X_test = fit_transform_tfidf(
        train_texts, test_texts, min_df=1, max_df=1.0, max_features=100
    )
    assert X_train.shape[0] == 4
    assert X_test.shape[0] == 2
    assert "unseenwordxyz" not in vec.vocabulary_


def test_train_compare_and_persist_pipeline(tmp_path):
    # Create a small, clean, separable dataset in tmp_path to test full training & persistence
    real_docs = [
        f"Reuters official government ministry economic budget report statement number {i}"
        for i in range(25)
    ]
    fake_docs = [
        f"Shocking secret miracle cure conspiracy hoax clickbait exposed number {i}"
        for i in range(25)
    ]
    df = pd.DataFrame(
        {
            "title": [f"Title {i}" for i in range(50)],
            "text": real_docs + fake_docs,
            "label": ["REAL"] * 25 + ["FAKE"] * 25,
        }
    )
    csv_path = tmp_path / "mini_news.csv"
    df.to_csv(csv_path, index=False)

    model_path = tmp_path / "model.pkl"
    meta_path = tmp_path / "meta.json"
    reports_dir = tmp_path / "reports"
    processed_dir = tmp_path / "processed"

    result = train_and_evaluate(
        dataset_path=csv_path,
        model_output_path=model_path,
        metadata_output_path=meta_path,
        reports_dir=reports_dir,
        processed_data_dir=processed_dir,
        test_size=0.2,
        random_state=42,
        save_artifacts=True,
    )

    assert model_path.exists()
    assert (tmp_path / "model.pkl.sha256").exists()
    assert meta_path.exists()
    assert "model_sha256" in result["metadata"]
    assert (processed_dir / "cleaned_news.csv").exists()
    assert (reports_dir / "model_comparison.png").exists()
    assert (reports_dir / "confusion_matrix_best.png").exists()
    assert (reports_dir / "class_distribution.png").exists()
    assert len(result["metadata"]["model_comparison"]) == 3

    loaded_pipeline = load_model(model_path, expected_sha256=result["metadata"]["model_sha256"])
    preds = loaded_pipeline.predict(
        ["Reuters official government ministry economic budget report"]
    )
    assert len(preds) == 1

