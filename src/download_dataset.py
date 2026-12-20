"""Download and prepare public fake news datasets (WELFake multi-publisher & ISOT)."""

from __future__ import annotations

import gzip
import logging
import shutil
from pathlib import Path

import pandas as pd
import requests

import config
from src.data_loader import load_dataset, save_processed_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Official WELFake multi-publisher benchmark (Verma et al., IEEE TCSS 2021)
# Combines Kaggle, McIntire, Reuters/ISOT, and BuzzFeed Political (72,134 articles).
WELFAKE_PARQUET_URL = (
    "https://huggingface.co/datasets/davanstrien/WELFake/resolve/main/data/"
    "train-00000-of-00001-290868f0a36350c5.parquet"
)

ISOT_TRUE_GZ_URL = (
    "https://raw.githubusercontent.com/StevenPeutz/Disinformation-NLP/master/DATA/UVIC-ISOT/True.csv.gz"
)
ISOT_FAKE_GZ_URL = (
    "https://raw.githubusercontent.com/StevenPeutz/Disinformation-NLP/master/DATA/UVIC-ISOT/Fake.csv.gz"
)


def _download_file(url: str, target_path: Path) -> None:
    """Stream-download a remote file to target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s ...", url)
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(target_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    f.write(chunk)


def prepare_welfake_dataset(
    parquet_path: Path | None = None,
    output_csv: Path = config.DEFAULT_COMBINED_DATASET_PATH,
    force: bool = False,
) -> None:
    """Download and normalize the WELFake multi-publisher dataset into data/raw/fake_news_dataset.csv.

    Note: In the WELFake release (Zenodo Record 4561253 / davanstrien/WELFake),
    numeric label 0 corresponds to REAL news (Reuters, NYT, Washington Post, etc.)
    and numeric label 1 corresponds to FAKE news. This function explicitly verifies
    that orientation using Reuters wire articles before writing canonical string
    labels ('REAL' / 'FAKE') so label inversion can never occur.
    """
    local_parquet = parquet_path or (config.RAW_DATA_DIR / "welfake.parquet")

    if force or not output_csv.exists():
        if force or not local_parquet.exists():
            _download_file(WELFAKE_PARQUET_URL, local_parquet)
        else:
            logger.info("Using existing parquet file %s", local_parquet)

        logger.info("Reading WELFake parquet and verifying label orientation...")
        raw_df = pd.read_parquet(local_parquet)

        # Verify label semantics directly against Reuters wire articles
        reuters_mask = raw_df["text"].fillna("").str.contains(r"\(Reuters\)", regex=True)
        rate_0 = float(reuters_mask[raw_df["label"] == 0].mean())
        rate_1 = float(reuters_mask[raw_df["label"] == 1].mean())
        if rate_0 > rate_1:
            label_map = {0: config.LABEL_REAL, 1: config.LABEL_FAKE}
        else:
            label_map = {1: config.LABEL_REAL, 0: config.LABEL_FAKE}
        logger.info(
            "Verified WELFake label mapping (Reuters rate: label 0=%.3f, label 1=%.3f) -> %s",
            rate_0,
            rate_1,
            label_map,
        )

        export_df = pd.DataFrame(
            {
                "title": raw_df["title"].fillna("").astype(str),
                "text": raw_df["text"].fillna("").astype(str),
                "label": raw_df["label"].map(label_map),
            }
        )
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        export_df.to_csv(output_csv, index=False, encoding="utf-8")
        logger.info("Wrote normalized WELFake CSV (%d rows) to %s", len(export_df), output_csv)

        # Remove intermediate parquet cache once CSV is written cleanly
        if parquet_path is None and local_parquet.exists():
            local_parquet.unlink(missing_ok=True)
    else:
        logger.info("Found existing %s", output_csv)

    df, stats = load_dataset(dataset_path=output_csv)
    save_processed_dataset(df, stats)
    logger.info("WELFake dataset ready! Total unique valid samples: %d", stats["total_samples"])
    logger.info("Class distribution: %s", stats["class_counts"])


def _download_and_extract_gz(url: str, target_csv_path: Path) -> None:
    """Download a .csv.gz file and extract it to target_csv_path."""
    target_csv_path.parent.mkdir(parents=True, exist_ok=True)
    gz_path = target_csv_path.with_suffix(".csv.gz")
    _download_file(url, gz_path)

    logger.info("Extracting %s -> %s ...", gz_path.name, target_csv_path.name)
    with gzip.open(gz_path, "rb") as f_in, open(target_csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    gz_path.unlink(missing_ok=True)


def ensure_isot_dataset(force: bool = False) -> None:
    """Optional helper: Download UVic ISOT True.csv and Fake.csv."""
    true_path = config.DEFAULT_TRUE_CSV_PATH
    fake_path = config.DEFAULT_FAKE_CSV_PATH

    if force or not true_path.exists():
        _download_and_extract_gz(ISOT_TRUE_GZ_URL, true_path)
    if force or not fake_path.exists():
        _download_and_extract_gz(ISOT_FAKE_GZ_URL, fake_path)

    df, stats = load_dataset(true_csv_path=true_path, fake_csv_path=fake_path)
    save_processed_dataset(df, stats)
    logger.info("ISOT dataset ready! Total valid samples: %d", stats["total_samples"])


if __name__ == "__main__":
    prepare_welfake_dataset()
