"""Tests for prediction, input validation, and invalid model handling."""

import joblib
import pandas as pd
import pytest

from src.predict import (
    InvalidInputError,
    ModelLoadError,
    load_model,
    predict_news,
    validate_input,
)
from src.train import train_and_evaluate


def test_validate_input_rejects_empty_and_short():
    with pytest.raises(InvalidInputError):
        validate_input("")
    with pytest.raises(InvalidInputError):
        validate_input("   ")
    with pytest.raises(InvalidInputError):
        validate_input("Too short")
    with pytest.raises(InvalidInputError):
        validate_input(None)


def test_load_model_missing_or_invalid(tmp_path):
    with pytest.raises(ModelLoadError):
        load_model(tmp_path / "nonexistent.pkl")

    bad_ext = tmp_path / "model.bin"
    bad_ext.write_bytes(b"not a pickle")
    with pytest.raises(ModelLoadError, match="unsupported extension"):
        load_model(bad_ext)

    bad_file = tmp_path / "bad_model.pkl"
    joblib.dump({"not": "a pipeline"}, bad_file)
    with pytest.raises(ModelLoadError):
        load_model(bad_file)


def test_load_model_rejects_tampered_sha256(tmp_path):
    fake_pkl = tmp_path / "tampered.pkl"
    fake_pkl.write_bytes(b"original payload")
    sidecar = tmp_path / "tampered.pkl.sha256"
    sidecar.write_text("0" * 64 + "\n", encoding="utf-8")

    with pytest.raises(ModelLoadError, match="SHA-256 mismatch"):
        load_model(fake_pkl)


def test_end_to_end_real_and_fake_prediction(tmp_path):
    real_docs = [
        f"Reuters Washington official senate committee passed legislation budget report {i}"
        for i in range(25)
    ]
    fake_docs = [
        f"Shocking secret alien conspiracy miracle pill doctors hate exposed {i}"
        for i in range(25)
    ]
    df = pd.DataFrame(
        {
            "title": [f"Headline {i}" for i in range(50)],
            "text": real_docs + fake_docs,
            "label": ["REAL"] * 25 + ["FAKE"] * 25,
        }
    )
    csv_path = tmp_path / "news.csv"
    df.to_csv(csv_path, index=False)

    model_path = tmp_path / "model.pkl"
    meta_path = tmp_path / "meta.json"
    trained = train_and_evaluate(
        dataset_path=csv_path,
        model_output_path=model_path,
        metadata_output_path=meta_path,
        reports_dir=tmp_path / "reports",
        processed_data_dir=tmp_path / "processed",
        save_artifacts=True,
    )

    meta = trained["metadata"]
    loaded_model = load_model(model_path, expected_sha256=meta["model_sha256"])

    real_res = predict_news(
        text="Reuters Washington official senate committee passed legislation budget report today.",
        title="Senate Budget Vote",
        model=loaded_model,
        metadata=meta,
    )
    assert real_res["prediction"] == "REAL"
    assert real_res["confidence"]["type"] in ("probability", "decision_score")
    assert "not an independent fact-checking" in real_res["disclaimer"].lower()

    fake_res = predict_news(
        text="Shocking secret alien conspiracy miracle pill doctors hate exposed online!",
        title="Secret Conspiracy",
        model=loaded_model,
        metadata=meta,
    )
    assert fake_res["prediction"] == "FAKE"


def test_persisted_production_model_inference_contract():
    """Verify the trained production model loads with SHA-256 verification and returns valid schema."""
    import config
    from src.predict import load_metadata

    if not config.MODEL_PATH.exists() or not config.MODEL_METADATA_PATH.exists():
        pytest.skip("Production model not trained yet.")

    meta = load_metadata(config.MODEL_METADATA_PATH)
    model = load_model(config.MODEL_PATH, expected_sha256=meta.get("model_sha256"))
    res = predict_news(
        text=(
            "The central bank announced its quarterly monetary policy update after reviewing "
            "employment, inflation, and consumer spending indicators across major sectors."
        ),
        title="Quarterly Monetary Policy Update",
        model=model,
        metadata=meta,
    )
    assert res["prediction"] in {config.LABEL_REAL, config.LABEL_FAKE}
    assert res["selected_model"] == meta["selected_model"]
    assert res["confidence"]["type"] in ("probability", "decision_score", "none")
    if res["confidence"]["type"] == "decision_score":
        assert res["confidence"]["predicted_probability"] is None
        assert isinstance(res["confidence"]["decision_score"], float)
    assert res["cleaned_word_count"] > 0
    assert len(res["explanation"]) > 20
    assert "not an independent fact-checking" in res["disclaimer"].lower()

