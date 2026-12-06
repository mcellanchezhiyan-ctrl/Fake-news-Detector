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
LOGISTIC_REGRESSION_PARAMS = {
    "max_iter": 1000,
    "C": 1.0,
    "random_state": RANDOM_STATE,
    "solver": "liblinear",
}
MULTINOMIAL_NB_PARAMS = {
    "alpha": 0.5,
}
LINEAR_SVC_PARAMS = {
    "C": 1.0,
    "random_state": RANDOM_STATE,
    "max_iter": 2000,
}

# Dataset source documentation
DATASET_SOURCE_NAME: str = "ISOT Fake News Dataset (University of Victoria)"
DATASET_SOURCE_URL: str = "https://onlineacademiccommunity.uvic.ca/isot/2022/11/27/fake-news-detection-datasets/"
