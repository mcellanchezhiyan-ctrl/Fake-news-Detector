"""Download and prepare the public UVic ISOT Fake News Dataset."""

from __future__ import annotations

import gzip
import logging
import shutil
from pathlib import Path
import requests

import config
from src.data_loader import load_dataset, save_processed_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

ISOT_TRUE_GZ_URL = (
    "https://raw.githubusercontent.com/StevenPeutz/Disinformation-NLP/master/DATA/UVIC-ISOT/True.csv.gz"
)
ISOT_FAKE_GZ_URL = (
    "https://raw.githubusercontent.com/StevenPeutz/Disinformation-NLP/master/DATA/UVIC-ISOT/Fake.csv.gz"
)


def _download_and_extract_gz(url: str, target_csv_path: Path) -> None:
    """Download a .csv.gz file and extract it to target_csv_path."""
    target_csv_path.parent.mkdir(parents=True, exist_ok=True)
    gz_path = target_csv_path.with_suffix(".csv.gz")

    logger.info("Downloading %s ...", url)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(gz_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    logger.info("Extracting %s -> %s ...", gz_path.name, target_csv_path.name)
    with gzip.open(gz_path, "rb") as f_in, open(target_csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    gz_path.unlink(missing_ok=True)


def ensure_isot_dataset(force: bool = False) -> None:
    """Download ISOT True.csv and Fake.csv if not already present, then validate."""
    true_path = config.DEFAULT_TRUE_CSV_PATH
    fake_path = config.DEFAULT_FAKE_CSV_PATH

    if force or not true_path.exists():
        _download_and_extract_gz(ISOT_TRUE_GZ_URL, true_path)
    else:
        logger.info("Found existing %s", true_path)

    if force or not fake_path.exists():
        _download_and_extract_gz(ISOT_FAKE_GZ_URL, fake_path)
    else:
        logger.info("Found existing %s", fake_path)

    df, stats = load_dataset(true_csv_path=true_path, fake_csv_path=fake_path)
    save_processed_dataset(df, stats)
    logger.info("Dataset ready! Total valid samples: %d", stats["total_samples"])
    logger.info("Class distribution: %s", stats["class_counts"])


if __name__ == "__main__":
    ensure_isot_dataset()

