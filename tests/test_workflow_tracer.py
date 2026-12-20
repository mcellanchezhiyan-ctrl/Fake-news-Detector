"""Tests for the step-by-step workflow pipeline tracer."""

import pytest

import config
from src.predict import load_metadata, load_model
from src.workflow_tracer import trace_pipeline


def test_trace_pipeline_end_to_end_stages_and_math():
    if not config.MODEL_PATH.exists() or not config.MODEL_METADATA_PATH.exists():
        pytest.skip("Production model not trained yet.")

    meta = load_metadata(config.MODEL_METADATA_PATH)
    model = load_model(config.MODEL_PATH, expected_sha256=meta.get("model_sha256"))

    sample = (
        "WASHINGTON (Reuters) - Bank of England keeps interest rates on hold "
        "in December decision while reviewing inflation data!"
    )
    trace = trace_pipeline(sample, model=model, metadata=meta, run_live_web=False)

    # Stage 1: Normalization & dateline stripping
    assert "reuters" not in trace["normalized_text"]
    assert trace["normalized_text"] == trace["normalized_text"].lower()

    # Stage 2: Tokenization, stopword filtering, and lemmatization
    assert len(trace["raw_tokens"]) > len(trace["kept_tokens"])
    assert any(r["reason"] == "stopword" for r in trace["removed_tokens"])
    lemma_map = {p["token"]: p["lemma"] for p in trace["lemmatization_pairs"]}
    assert lemma_map.get("rates") == "rate"

    # Stage 3: TF-IDF stats
    assert trace["tfidf_stats"]["vocabulary_size"] == 25000
    assert trace["tfidf_stats"]["matched_features"] > 0
    assert abs(trace["tfidf_stats"]["l2_norm"] - 1.0) < 0.01

    # Stage 4: Linear SVM dot-product sum matches exact decision_score
    computed_sum = sum(c["contribution"] for c in trace["feature_contributions"]) + trace["intercept"]
    assert trace["decision_score"] is not None
    assert abs(computed_sum - trace["decision_score"]) < 0.01
    assert trace["ml_prediction"] in {config.LABEL_REAL, config.LABEL_FAKE}

    # Stage 5: Search query distillation
    assert "bank" in trace["extracted_search_query"].lower()
    assert "england" in trace["extracted_search_query"].lower()
    assert trace["web_result"] is None
