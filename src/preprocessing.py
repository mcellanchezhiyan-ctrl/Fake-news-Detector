"""Reusable NLP text preprocessing module and Scikit-learn transformer."""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from typing import Iterable, List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.base import BaseEstimator, TransformerMixin

import config

logger = logging.getLogger(__name__)

# Ensure project-local NLTK data directory is always on nltk.data.path
_NLTK_DIR_STR = str(config.NLTK_DATA_DIR)
if _NLTK_DIR_STR not in nltk.data.path:
    nltk.data.path.insert(0, _NLTK_DIR_STR)

# Compiled regex patterns for performance
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def ensure_nltk_resources() -> None:
    """Download required NLTK corpora into project-local data/nltk_data if missing."""
    nltk_dir = str(config.NLTK_DATA_DIR)
    if nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, nltk_dir)
    config.NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)

    resources = [
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for resource_path, download_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.data.find(f"{resource_path}.zip")
            except LookupError:
                try:
                    nltk.download(download_name, download_dir=nltk_dir, quiet=True)
                except Exception as exc:
                    logger.warning("Could not download NLTK resource %s: %s", download_name, exc)


def _get_stopwords() -> set[str]:
    """Load English stopwords from NLTK with safe fallback."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        ensure_nltk_resources()
        try:
            return set(stopwords.words("english"))
        except LookupError:
            logger.warning("NLTK stopwords unavailable; proceeding without stopword removal.")
            return set()


def _safe_tokenize(text: str) -> List[str]:
    """Tokenize text using NLTK word_tokenize with whitespace fallback."""
    if not text:
        return []
    try:
        return nltk.word_tokenize(text)
    except LookupError:
        ensure_nltk_resources()
        try:
            return nltk.word_tokenize(text)
        except LookupError:
            return text.split()


def clean_text(
    text: Optional[str],
    remove_stopwords: bool = config.DEFAULT_REMOVE_STOPWORDS,
    lemmatize: bool = config.DEFAULT_LEMMATIZE,
    stem: bool = config.DEFAULT_STEM,
    stopword_set: Optional[set[str]] = None,
    lemmatizer: Optional[WordNetLemmatizer] = None,
    stemmer: Optional[PorterStemmer] = None,
) -> str:
    """Clean and normalize a single news article string.

    Handles None, NaN, empty strings, HTML tags, URLs, Unicode, and large texts.
    """
    if text is None or not isinstance(text, str):
        if text is None:
            return ""
        # Handle pandas NaN / float / non-string gracefully
        text_str = str(text)
        if text_str.lower() == "nan":
            return ""
        text = text_str

    if not text.strip():
        return ""

    # Normalize Unicode (fold accents to ASCII where possible) & unescape HTML entities
    text = html.unescape(text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

    # Remove HTML tags, URLs, and email addresses
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)

    # Lowercase normalization
    text = text.lower()

    # Keep alphabetic characters and spaces
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()

    if not text:
        return ""

    tokens = _safe_tokenize(text)

    if remove_stopwords:
        sw = stopword_set if stopword_set is not None else _get_stopwords()
        tokens = [tok for tok in tokens if tok not in sw and len(tok) > 1]
    else:
        tokens = [tok for tok in tokens if len(tok) > 1]

    if lemmatize and not stem:
        lem = lemmatizer if lemmatizer is not None else WordNetLemmatizer()
        try:
            tokens = [lem.lemmatize(tok) for tok in tokens]
        except LookupError:
            ensure_nltk_resources()
            try:
                tokens = [lem.lemmatize(tok) for tok in tokens]
            except LookupError:
                pass
    elif stem:
        stm = stemmer if stemmer is not None else PorterStemmer()
        tokens = [stm.stem(tok) for tok in tokens]

    return " ".join(tokens)


class TextPreprocessor(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible text preprocessing transformer.

    Ensures identical preprocessing between training and inference pipelines.
    """

    def __init__(
        self,
        remove_stopwords: bool = config.DEFAULT_REMOVE_STOPWORDS,
        lemmatize: bool = config.DEFAULT_LEMMATIZE,
        stem: bool = config.DEFAULT_STEM,
    ) -> None:
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stem = stem

    def fit(self, X: Iterable[str], y: Optional[Iterable] = None) -> "TextPreprocessor":
        """Stateless fit method; ensures NLTK resources are available."""
        ensure_nltk_resources()
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        """Transform an iterable of raw text strings into cleaned text strings."""
        sw = _get_stopwords() if self.remove_stopwords else set()
        lem = WordNetLemmatizer() if (self.lemmatize and not self.stem) else None
        stm = PorterStemmer() if self.stem else None

        return [
            clean_text(
                text,
                remove_stopwords=self.remove_stopwords,
                lemmatize=self.lemmatize,
                stem=self.stem,
                stopword_set=sw,
                lemmatizer=lem,
                stemmer=stm,
            )
            for text in X
        ]
