"""Centralized configuration for the Fake News Detection application."""

from pathlib import Path
from typing import Tuple

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
NLTK_DATA_DIR: Path = DATA_DIR / "nltk_data"
MODELS_DIR: Path = BASE_DIR / "models"
REPORTS_DIR: Path = BASE_DIR / "reports"
EVALUATION_REPORTS_DIR: Path = REPORTS_DIR / "evaluation"

# Default dataset paths
DEFAULT_COMBINED_DATASET_PATH: Path = RAW_DATA_DIR / "fake_news_dataset.csv"
DEFAULT_TRUE_CSV_PATH: Path = RAW_DATA_DIR / "True.csv"
DEFAULT_FAKE_CSV_PATH: Path = RAW_DATA_DIR / "Fake.csv"
PROCESSED_DATASET_PATH: Path = PROCESSED_DATA_DIR / "cleaned_news.csv"
DATASET_STATS_PATH: Path = PROCESSED_DATA_DIR / "dataset_stats.json"

# Model persistence paths
MODEL_PATH: Path = MODELS_DIR / "fake_news_model.pkl"
MODEL_METADATA_PATH: Path = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH: Path = EVALUATION_REPORTS_DIR / "evaluation_report.json"

# Reproducibility & splitting
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# Label mapping
LABEL_REAL: str = "REAL"
LABEL_FAKE: str = "FAKE"
LABEL_TO_INT = {LABEL_FAKE: 0, LABEL_REAL: 1}
INT_TO_LABEL = {0: LABEL_FAKE, 1: LABEL_REAL}

# NLP preprocessing defaults
DEFAULT_REMOVE_STOPWORDS: bool = True
DEFAULT_LEMMATIZE: bool = True
DEFAULT_STEM: bool = False
MIN_TEXT_LENGTH: int = 20  # minimum characters for meaningful analysis

# TF-IDF feature extraction defaults
TFIDF_MAX_FEATURES: int = 25000
TFIDF_NGRAM_RANGE: Tuple[int, int] = (1, 2)
TFIDF_MIN_DF: int = 3
TFIDF_MAX_DF: float = 0.90
TFIDF_SUBLINEAR_TF: bool = True

# Model training defaults
# fit_intercept=False prevents length/prior intercept bias against shorter or
# out-of-domain real news articles on L2-normalized TF-IDF document vectors.
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
    "C": 1.0,
    "fit_intercept": False,
    "random_state": RANDOM_STATE,
    "solver": "liblinear",
}
MULTINOMIAL_NB_PARAMS = {
    "alpha": 0.5,
}
LINEAR_SVC_PARAMS = {
    "C": 0.5,
    "fit_intercept": False,
    "random_state": RANDOM_STATE,
    "max_iter": 2000,
}

# Dataset source documentation
DATASET_SOURCE_NAME: str = "WELFake Multi-Publisher Fake News Dataset (Verma et al., IEEE TCSS 2021)"
DATASET_SOURCE_URL: str = "https://zenodo.org/records/4561253"

# Web Screening Agent settings (10 predefined trusted sources)
MIN_QUERY_LENGTH: int = 10
WEB_VERIFY_TIMEOUT: int = 8
WEB_VERIFY_MAX_WORKERS: int = 5
WEB_SCRAPE_TOP_N: int = 4
WEB_MAX_ITEMS_PER_SOURCE: int = 4

TRUSTED_NEWS_SOURCES = [
    {
        "id": "reuters",
        "name": "Reuters",
        "domain": "reuters.com",
        "category": "Global News",
        "homepage": "https://www.reuters.com",
    },
    {
        "id": "apnews",
        "name": "AP News",
        "domain": "apnews.com",
        "category": "Global News",
        "homepage": "https://apnews.com",
    },
    {
        "id": "bbc",
        "name": "BBC News",
        "domain": "bbc.com",
        "category": "World & Culture",
        "homepage": "https://www.bbc.com/news",
    },
    {
        "id": "guardian",
        "name": "The Guardian",
        "domain": "theguardian.com",
        "category": "World, Culture & Film",
        "homepage": "https://www.theguardian.com",
    },
    {
        "id": "npr",
        "name": "NPR",
        "domain": "npr.org",
        "category": "General & Culture",
        "homepage": "https://www.npr.org",
    },
    {
        "id": "variety",
        "name": "Variety",
        "domain": "variety.com",
        "category": "Film & Entertainment",
        "homepage": "https://variety.com",
    },
    {
        "id": "thr",
        "name": "The Hollywood Reporter",
        "domain": "hollywoodreporter.com",
        "category": "Film & Entertainment",
        "homepage": "https://www.hollywoodreporter.com",
    },
    {
        "id": "ign",
        "name": "IGN",
        "domain": "ign.com",
        "category": "Entertainment & Sci-Fi",
        "homepage": "https://www.ign.com",
    },
    {
        "id": "verge",
        "name": "The Verge",
        "domain": "theverge.com",
        "category": "Tech & Entertainment",
        "homepage": "https://www.theverge.com",
    },
    {
        "id": "snopes",
        "name": "Snopes",
        "domain": "snopes.com",
        "category": "Fact-Checking",
        "homepage": "https://www.snopes.com",
    },
]
