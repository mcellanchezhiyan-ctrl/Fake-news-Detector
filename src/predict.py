"""Inference and prediction module with input validation and safe model loading."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
from sklearn.pipeline import Pipeline

import config
from src.feature_extraction import get_top_tfidf_terms

logger = logging.getLogger(__name__)

_ALLOWED_MODEL_SUFFIXES = {".pkl", ".joblib"}


class ModelLoadError(Exception):
    """Raised when the trained model or metadata cannot be loaded safely."""


class InvalidInputError(Exception):
    """Raised when user-submitted news text fails validation."""


def compute_file_sha256(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_model(
    model_path: Path = config.MODEL_PATH,
    expected_sha256: Optional[str] = None,
) -> Pipeline:
    """Safely load the persisted Scikit-learn Pipeline from disk.

    Validates file existence, extension, SHA-256 integrity (against `expected_sha256`
    or an adjacent `<model>.sha256` file before deserializing), and verifies that
    the loaded object is a Scikit-learn Pipeline with 'preprocessor', 'tfidf',
    and 'classifier' steps.
    """
    path = Path(model_path).resolve()
    if not path.exists():
        raise ModelLoadError(
            f"Trained model file not found at {path}. "
            "Run 'python -m src.train' to train and save the model first."
        )
    if not path.is_file():
        raise ModelLoadError(f"Model path is not a regular file: {path}")
    if path.suffix.lower() not in _ALLOWED_MODEL_SUFFIXES:
        raise ModelLoadError(
            f"Refusing to load model with unsupported extension '{path.suffix}'. "
            f"Allowed extensions: {sorted(_ALLOWED_MODEL_SUFFIXES)}"
        )

    checksum_to_verify = expected_sha256
    sidecar_path = Path(f"{path}.sha256")
    if checksum_to_verify is None and sidecar_path.exists() and sidecar_path.is_file():
        checksum_to_verify = sidecar_path.read_text(encoding="utf-8").strip().lower()

    if checksum_to_verify is not None:
        actual_sha256 = compute_file_sha256(path).lower()
        if actual_sha256 != checksum_to_verify.lower():
            raise ModelLoadError(
                f"Model integrity check failed for {path}: SHA-256 mismatch. "
                "Refusing to deserialize potentially tampered or untrusted model artifact."
            )

    try:
        model = joblib.load(path)
    except Exception as exc:
        raise ModelLoadError(f"Failed to deserialize model at {path}: {exc}") from exc

    if not isinstance(model, Pipeline):
        raise ModelLoadError(
            f"Invalid model artifact type: expected sklearn.pipeline.Pipeline, got {type(model).__name__}."
        )
    for step_name in ("preprocessor", "tfidf", "classifier"):
        if step_name not in model.named_steps:
            raise ModelLoadError(f"Loaded Pipeline is missing required step '{step_name}'.")

    return model


def load_metadata(metadata_path: Path = config.MODEL_METADATA_PATH) -> Dict[str, Any]:
    """Load saved model metadata JSON if available."""
    path = Path(metadata_path)
    if not path.exists() or not path.is_file():
        raise ModelLoadError(
            f"Model metadata file not found at {path}. "
            "Run 'python -m src.train' to generate model metadata."
        )
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        raise ModelLoadError(f"Failed to read model metadata at {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ModelLoadError("Model metadata JSON must be an object.")
    return data


def validate_input(text: Optional[str], title: Optional[str] = "") -> str:
    """Validate and combine optional title and news article text."""
    if text is None or not isinstance(text, str):
        raise InvalidInputError("Article text must be a non-empty string.")

    clean_body = text.strip()
    clean_title = title.strip() if isinstance(title, str) else ""
    combined = f"{clean_title} {clean_body}".strip() if clean_title else clean_body

    if not combined:
        raise InvalidInputError("Please enter a news article or headline to analyze.")
    if len(combined) < config.MIN_TEXT_LENGTH:
        raise InvalidInputError(
            f"Input is too short ({len(combined)} characters). "
            f"Please provide at least {config.MIN_TEXT_LENGTH} characters of news text for reliable analysis."
        )
    return combined


def _get_top_contributing_terms(
    pipeline: Pipeline,
    cleaned_text: str,
    predicted_int: int,
    top_n: int = 8,
) -> List[Tuple[str, float]]:
    """Extract top terms in the article contributing to the prediction."""
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    tfidf_vec = vectorizer.transform([cleaned_text])

    if tfidf_vec.nnz == 0:
        return []

    # For linear models with coef_, compute signed contribution = tfidf_weight * coef
    if hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        feature_names = vectorizer.get_feature_names_out()
        row = tfidf_vec.tocoo()
        contributions = []
        sign = 1.0 if predicted_int == 1 else -1.0
        for idx, weight in zip(row.col, row.data):
            contrib = float(weight * coefs[idx] * sign)
            if contrib > 0:
                contributions.append((str(feature_names[idx]), round(contrib, 4)))
        contributions.sort(key=lambda item: item[1], reverse=True)
        if contributions:
            return contributions[:top_n]

    return get_top_tfidf_terms(vectorizer, tfidf_vec, top_n=top_n)


def predict_news(
    text: str,
    title: str = "",
    model: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict whether a news article is likely REAL or FAKE.

    Returns a structured dictionary with prediction, honest confidence/decision score,
    model name, top contributing terms, and verification disclaimer.
    """
    combined_input = validate_input(text, title=title)
    pipeline = model if model is not None else load_model()

    preprocessor = pipeline.named_steps["preprocessor"]
    cleaned_list = preprocessor.transform([combined_input])
    cleaned_text = cleaned_list[0]

    if not cleaned_text or len(cleaned_text.split()) < 2:
        raise InvalidInputError(
            "After NLP cleaning, the input contained too few meaningful words to analyze."
        )

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    X_vec = vectorizer.transform([cleaned_text])

    if X_vec.nnz == 0:
        raise InvalidInputError(
            "None of the words in the input matched the trained model's vocabulary."
        )

    pred_int = int(classifier.predict(X_vec)[0])
    pred_label = config.INT_TO_LABEL[pred_int]

    confidence_info: Dict[str, Any]
    if hasattr(classifier, "predict_proba"):
        probs = classifier.predict_proba(X_vec)[0]
        confidence_info = {
            "type": "probability",
            "predicted_probability": round(float(probs[pred_int]), 4),
            "prob_fake": round(float(probs[0]), 4),
            "prob_real": round(float(probs[1]), 4),
            "decision_score": None,
        }
    elif hasattr(classifier, "decision_function"):
        raw_score = float(classifier.decision_function(X_vec)[0])
        confidence_info = {
            "type": "decision_score",
            "predicted_probability": None,
            "prob_fake": None,
            "prob_real": None,
            "decision_score": round(raw_score, 4),
        }
    else:
        confidence_info = {
            "type": "none",
            "predicted_probability": None,
            "prob_fake": None,
            "prob_real": None,
            "decision_score": None,
        }

    model_name = (
        metadata.get("selected_model")
        if isinstance(metadata, dict) and metadata.get("selected_model")
        else type(classifier).__name__
    )

    top_terms = _get_top_contributing_terms(pipeline, cleaned_text, pred_int, top_n=8)
    terms_str = ", ".join(t[0] for t in top_terms[:5]) if top_terms else "overall vocabulary patterns"

    explanation = (
        f"Based on learned TF-IDF n-gram patterns from the training corpus, the {model_name} "
        f"classifier assessed this article's language and phrasing as most consistent with "
        f"{pred_label} news (key contributing terms: {terms_str})."
    )

    return {
        "prediction": pred_label,
        "prediction_int": pred_int,
        "selected_model": model_name,
        "confidence": confidence_info,
        "top_contributing_terms": top_terms,
        "cleaned_word_count": len(cleaned_text.split()),
        "explanation": explanation,
        "disclaimer": (
            "Important: This is an automated text-classification assessment based on statistical "
            "patterns in the training dataset—not an independent fact-checking or truth-verification system."
        ),
    }

