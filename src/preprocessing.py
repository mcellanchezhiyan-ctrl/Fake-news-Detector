"""Reusable NLP text preprocessing module and Scikit-learn transformer."""

from __future__ import annotations

import html
import logging
import re
import unicodedata
from typing import Dict, Iterable, List, Optional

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

# Normalize typographic punctuation to ASCII before folding so curly vs straight
# quotes/apostrophes never act as spurious publisher shortcuts.
_TYPOGRAPHIC_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00a0": " ",
    }
)

# Compiled lowercase regex patterns (fast, linear-time, no catastrophic backtracking)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.|pic\.twitter\.com/|twitter\.com/)\S+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_HANDLE_RE = re.compile(r"@\w+")
_DATELINE_RE = re.compile(
    r"\((?:reuters|ap|afp|upi|bloomberg|xinhua|bbc|cnn)\)\s*[-:]?\s*"
)
_PUB_SUFFIX_RE = re.compile(
    r"[-|]\s*(?:the\s+new\s+york\s+times|breitbart(?:\s+news)?|reuters|"
    r"associated\s+press|washington\s+post|fox\s+news|cnn|bbc\s+news)\b"
)
_FOLLOW_TWITTER_RE = re.compile(r"follow\s+[^\n.]{0,60}\btwitter\b[^\n.]{0,40}")
_FEATURED_IMG_RE = re.compile(r"featured\s+image[^\n.]{0,100}")
_PHOTO_BY_RE = re.compile(r"photo\s+by\s+[^\n.]{0,80}")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")

# Publisher / scraper tokens that leak source identity rather than news content
_PUBLISHER_ARTIFACT_TOKENS = frozenset(
    {
        "reuters",
        "breitbart",
        "getty",
        "http",
        "https",
        "com",
        "www",
        "twitter",
        "pic",
        "via",
        "featured",
        "wire",
        "subscribe",
    }
)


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


def clean_text(
    text: Optional[str],
    remove_stopwords: bool = config.DEFAULT_REMOVE_STOPWORDS,
    lemmatize: bool = config.DEFAULT_LEMMATIZE,
    stem: bool = config.DEFAULT_STEM,
    strip_publisher_artifacts: bool = True,
    stopword_set: Optional[set[str]] = None,
    lemmatizer: Optional[WordNetLemmatizer] = None,
    stemmer: Optional[PorterStemmer] = None,
    lemma_cache: Optional[Dict[str, str]] = None,
) -> str:
    """Clean and normalize a single news article string.

    Handles None, NaN, empty strings, HTML tags, URLs, Unicode, typographic
    quotes, wire-service datelines, scraper boilerplate, and large texts.
    """
    if text is None or not isinstance(text, str):
        if text is None:
            return ""
        text_str = str(text)
        if text_str.lower() == "nan":
            return ""
        text = text_str

    if not text.strip():
        return ""

    # Unescape HTML entities and normalize typographic punctuation before ASCII folding
    if "&" in text:
        text = html.unescape(text)
    text = text.translate(_TYPOGRAPHIC_TRANSLATION)
    if not text.isascii():
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")

    # Lowercase normalization
    text = text.lower()

    # Remove HTML tags, URLs, emails, and social handles
    if "<" in text:
        text = _HTML_TAG_RE.sub(" ", text)
    if "http" in text or "www." in text or "twitter.com" in text:
        text = _URL_RE.sub(" ", text)
    if "@" in text:
        text = _EMAIL_RE.sub(" ", text)
        text = _HANDLE_RE.sub(" ", text)

    # Strip wire datelines, title publisher suffixes, and scraper boilerplate
    if strip_publisher_artifacts:
        if "(" in text:
            text = _DATELINE_RE.sub(" ", text)
        if "-" in text or "|" in text:
            text = _PUB_SUFFIX_RE.sub(" ", text)
        if "twitter" in text:
            text = _FOLLOW_TWITTER_RE.sub(" ", text)
        if "featured image" in text:
            text = _FEATURED_IMG_RE.sub(" ", text)
        if "photo by" in text:
            text = _PHOTO_BY_RE.sub(" ", text)

    # Keep alphabetic characters and spaces
    text = _NON_ALPHA_RE.sub(" ", text)
    tokens = text.split()
    if not tokens:
        return ""

    excluded: set[str] = set()
    if remove_stopwords:
        sw = stopword_set if stopword_set is not None else _get_stopwords()
        excluded.update(sw)
    if strip_publisher_artifacts:
        excluded.update(_PUBLISHER_ARTIFACT_TOKENS)

    tokens = [tok for tok in tokens if len(tok) > 1 and tok not in excluded]
    if not tokens:
        return ""

    if lemmatize and not stem:
        lem = lemmatizer if lemmatizer is not None else WordNetLemmatizer()
        cache = lemma_cache if lemma_cache is not None else {}
        try:
            lemmatized: List[str] = []
            for tok in tokens:
                cached = cache.get(tok)
                if cached is None:
                    cached = lem.lemmatize(tok)
                    cache[tok] = cached
                lemmatized.append(cached)
            tokens = lemmatized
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
        strip_publisher_artifacts: bool = True,
    ) -> None:
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        self.stem = stem
        self.strip_publisher_artifacts = strip_publisher_artifacts

    def fit(self, X: Iterable[str], y: Optional[Iterable] = None) -> "TextPreprocessor":
        """Stateless fit method; ensures NLTK resources are available."""
        ensure_nltk_resources()
        return self

    def transform(self, X: Iterable[str]) -> List[str]:
        """Transform an iterable of raw text strings into cleaned text strings."""
        sw = _get_stopwords() if self.remove_stopwords else set()
        lem = WordNetLemmatizer() if (self.lemmatize and not self.stem) else None
        stm = PorterStemmer() if self.stem else None
        lemma_cache: Dict[str, str] = {}

        return [
            clean_text(
                text,
                remove_stopwords=self.remove_stopwords,
                lemmatize=self.lemmatize,
                stem=self.stem,
                strip_publisher_artifacts=self.strip_publisher_artifacts,
                stopword_set=sw,
                lemmatizer=lem,
                stemmer=stm,
                lemma_cache=lemma_cache,
            )
            for text in X
        ]
