"""Step-by-step pipeline tracer exposing tokenization, TF-IDF, ML math, and web screening."""

from __future__ import annotations

import html
import math
import unicodedata
from typing import Any, Dict, List, Optional

from nltk.stem import WordNetLemmatizer
from sklearn.pipeline import Pipeline

import config
from src.predict import load_model, validate_input
from src.preprocessing import (
    _DATELINE_RE,
    _EMAIL_RE,
    _FEATURED_IMG_RE,
    _FOLLOW_TWITTER_RE,
    _HANDLE_RE,
    _HTML_TAG_RE,
    _NON_ALPHA_RE,
    _PHOTO_BY_RE,
    _PUBLISHER_ARTIFACT_TOKENS,
    _PUB_SUFFIX_RE,
    _TYPOGRAPHIC_TRANSLATION,
    _URL_RE,
    _get_stopwords,
    ensure_nltk_resources,
)
from src.web_verifier import extract_search_query, screen_all_trusted_sources


def trace_pipeline(
    text: str,
    title: str = "",
    model: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
    run_live_web: bool = False,
) -> Dict[str, Any]:
    """Execute and trace every stage of the Fake News Detection workflow on live text.

    Returns exact intermediate artifacts for:
      1. Text normalization & publisher-artifact stripping
      2. Tokenization, stopword/artifact filtering, and WordNet lemmatization
      3. TF-IDF unigram/bigram vectorization
      4. Linear ML classifier dot-product calculation (w · x + b)
      5. Search query distillation & optional live 10-source web screening
    """
    combined = validate_input(text, title=title)
    pipeline = model if model is not None else load_model()
    ensure_nltk_resources()

    # --- Stage 1: Normalization & Artifact Stripping ---
    step_text = combined
    if "&" in step_text:
        step_text = html.unescape(step_text)
    step_text = step_text.translate(_TYPOGRAPHIC_TRANSLATION)
    if not step_text.isascii():
        step_text = unicodedata.normalize("NFKD", step_text).encode("ascii", "ignore").decode("ascii")
    step_text = step_text.lower()

    if "<" in step_text:
        step_text = _HTML_TAG_RE.sub(" ", step_text)
    if "http" in step_text or "www." in step_text or "twitter.com" in step_text:
        step_text = _URL_RE.sub(" ", step_text)
    if "@" in step_text:
        step_text = _EMAIL_RE.sub(" ", step_text)
        step_text = _HANDLE_RE.sub(" ", step_text)
    if "(" in step_text:
        step_text = _DATELINE_RE.sub(" ", step_text)
    if "-" in step_text or "|" in step_text:
        step_text = _PUB_SUFFIX_RE.sub(" ", step_text)
    if "twitter" in step_text:
        step_text = _FOLLOW_TWITTER_RE.sub(" ", step_text)
    if "featured image" in step_text:
        step_text = _FEATURED_IMG_RE.sub(" ", step_text)
    if "photo by" in step_text:
        step_text = _PHOTO_BY_RE.sub(" ", step_text)

    alpha_only = _NON_ALPHA_RE.sub(" ", step_text)
    normalized_text = " ".join(alpha_only.split())

    # --- Stage 2: Tokenization, Filtering & WordNet Lemmatization ---
    raw_tokens = normalized_text.split()
    sw = _get_stopwords()
    lemmatizer = WordNetLemmatizer()

    kept_tokens: List[str] = []
    removed_tokens: List[Dict[str, str]] = []
    lemmatization_pairs: List[Dict[str, Any]] = []

    for tok in raw_tokens:
        if len(tok) <= 1:
            removed_tokens.append({"token": tok, "reason": "single_char"})
        elif tok in _PUBLISHER_ARTIFACT_TOKENS:
            removed_tokens.append({"token": tok, "reason": "publisher_artifact"})
        elif tok in sw:
            removed_tokens.append({"token": tok, "reason": "stopword"})
        else:
            kept_tokens.append(tok)
            lemma = lemmatizer.lemmatize(tok)
            lemmatization_pairs.append(
                {"token": tok, "lemma": lemma, "changed": lemma != tok}
            )

    cleaned_text = " ".join(item["lemma"] for item in lemmatization_pairs)

    # --- Stage 3: TF-IDF Vectorization ---
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    X_vec = vectorizer.transform([cleaned_text])
    feature_names = vectorizer.get_feature_names_out()
    row = X_vec.tocoo()

    l2_norm = math.sqrt(float(sum(float(v) ** 2 for v in row.data))) if row.nnz > 0 else 0.0
    tfidf_stats = {
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "matched_features": int(row.nnz),
        "l2_norm": round(l2_norm, 4),
        "ngram_range": list(vectorizer.ngram_range),
    }

    # --- Stage 4: ML Model Classification Breakdown ---
    has_coef = hasattr(classifier, "coef_")
    coefs = classifier.coef_[0] if has_coef else None
    intercept = (
        float(classifier.intercept_[0])
        if hasattr(classifier, "intercept_") and hasattr(classifier.intercept_, "__len__")
        else (float(classifier.intercept_) if hasattr(classifier, "intercept_") else 0.0)
    )

    feature_contributions: List[Dict[str, Any]] = []
    for idx, tfidf_w in zip(row.col, row.data):
        fname = str(feature_names[idx])
        x_val = float(tfidf_w)
        w_val = float(coefs[idx]) if coefs is not None else 0.0
        contrib = x_val * w_val
        feature_contributions.append(
            {
                "feature": fname,
                "ngram_type": "bigram" if " " in fname else "unigram",
                "tfidf_weight": round(x_val, 4),
                "model_weight": round(w_val, 4),
                "contribution": round(contrib, 4),
                "direction": config.LABEL_REAL if contrib >= 0 else config.LABEL_FAKE,
            }
        )

    feature_contributions.sort(key=lambda item: abs(item["contribution"]), reverse=True)

    pred_int = int(classifier.predict(X_vec)[0]) if row.nnz > 0 else 0
    ml_prediction = config.INT_TO_LABEL[pred_int]
    decision_score: Optional[float] = None
    if row.nnz > 0 and hasattr(classifier, "decision_function"):
        decision_score = round(float(classifier.decision_function(X_vec)[0]), 4)

    model_name = (
        metadata.get("selected_model")
        if isinstance(metadata, dict) and metadata.get("selected_model")
        else type(classifier).__name__
    )

    # --- Stage 5: Search Query Distillation & Optional Live 10-Source Web Screening ---
    search_query = extract_search_query(text, title=title)
    web_result = (
        screen_all_trusted_sources(query=text, title=title, scrape_excerpts=True)
        if run_live_web
        else None
    )

    return {
        "raw_text": combined,
        "normalized_text": normalized_text,
        "raw_tokens": raw_tokens,
        "removed_tokens": removed_tokens,
        "kept_tokens": kept_tokens,
        "lemmatization_pairs": lemmatization_pairs,
        "cleaned_text": cleaned_text,
        "tfidf_stats": tfidf_stats,
        "feature_contributions": feature_contributions,
        "intercept": round(intercept, 4),
        "decision_score": decision_score,
        "ml_prediction": ml_prediction,
        "selected_model": model_name,
        "extracted_search_query": search_query,
        "web_result": web_result,
    }
