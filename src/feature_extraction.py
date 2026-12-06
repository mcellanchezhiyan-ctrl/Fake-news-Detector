"""TF-IDF feature extraction module using Scikit-learn."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer

import config


def build_tfidf_vectorizer(
    max_features: int = config.TFIDF_MAX_FEATURES,
    ngram_range: Tuple[int, int] = config.TFIDF_NGRAM_RANGE,
    min_df: int | float = config.TFIDF_MIN_DF,
    max_df: int | float = config.TFIDF_MAX_DF,
    sublinear_tf: bool = config.TFIDF_SUBLINEAR_TF,
) -> TfidfVectorizer:
    """Create a configured TfidfVectorizer instance.

    Note: Always fit this vectorizer ONLY on training data (directly or inside
    a Scikit-learn Pipeline) to prevent train/test data leakage.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        lowercase=False,  # Handled consistently by TextPreprocessor
        dtype=np.float32,
    )


def fit_transform_tfidf(
    train_texts: Iterable[str],
    test_texts: Optional[Iterable[str]] = None,
    **vectorizer_kwargs,
) -> Tuple[TfidfVectorizer, spmatrix, Optional[spmatrix]]:
    """Fit TF-IDF on training texts only and transform train (and optional test) texts."""
    vectorizer = build_tfidf_vectorizer(**vectorizer_kwargs)
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts) if test_texts is not None else None
    return vectorizer, X_train, X_test


def get_top_tfidf_terms(
    vectorizer: TfidfVectorizer,
    tfidf_vector: spmatrix,
    top_n: int = 10,
) -> List[Tuple[str, float]]:
    """Return the top-N highest-weighted TF-IDF terms for a single document vector."""
    if tfidf_vector.shape[0] != 1:
        raise ValueError("Expected a single-row sparse matrix (shape[0] == 1).")
    row = tfidf_vector.tocoo()
    if row.nnz == 0:
        return []
    feature_names = vectorizer.get_feature_names_out()
    pairs = sorted(
        zip(row.col, row.data),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]
    return [(str(feature_names[idx]), round(float(score), 4)) for idx, score in pairs]

