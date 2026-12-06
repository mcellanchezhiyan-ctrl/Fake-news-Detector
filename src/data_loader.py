"""Dataset loading, validation, cleaning, and statistics module."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

import config

logger = logging.getLogger(__name__)

# Accepted label aliases mapped to canonical labels
_REAL_ALIASES = {"real", "true", "1", "1.0", "reliable", "genuine", "legit"}
_FAKE_ALIASES = {"fake", "false", "0", "0.0", "unreliable", "hoax", "fabricated"}


class DatasetError(Exception):
    """Raised when dataset loading or validation fails."""


def normalize_label(value: Any) -> str:
    """Normalize a raw label value to 'REAL' or 'FAKE'.

    Args:
        value: Raw label from dataset (string, int, bool, etc.).

    Returns:
        Canonical label string: 'REAL' or 'FAKE'.

    Raises:
        DatasetError: If the label cannot be mapped to REAL or FAKE.
    """
    if pd.isna(value):
        raise DatasetError("Encountered missing (NaN) label value.")
    normalized = str(value).strip().lower()
    if normalized in _REAL_ALIASES:
        return config.LABEL_REAL
    if normalized in _FAKE_ALIASES:
        return config.LABEL_FAKE
    raise DatasetError(
        f"Unrecognized label value: {value!r}. Expected REAL/FAKE, TRUE/FALSE, or 1/0."
    )


def _read_csv_safe(path: Path) -> pd.DataFrame:
    """Read a CSV file with UTF-8 / latin-1 fallback and clear error reporting."""
    if not path.exists():
        raise DatasetError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise DatasetError(f"Dataset path is not a file: {path}")
    if path.stat().st_size == 0:
        raise DatasetError(f"Dataset file is empty: {path}")

    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=encoding)
            if df.empty:
                raise DatasetError(f"Dataset CSV contains no rows: {path}")
            return df
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetError(f"Dataset CSV is empty or malformed: {path}") from exc
        except pd.errors.ParserError as exc:
            raise DatasetError(f"Failed to parse CSV {path}: {exc}") from exc

    raise DatasetError(f"Could not decode CSV file with UTF-8 or Latin-1: {path}")


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase stripped names and map common aliases."""
    df = df.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]

    # Map common text column aliases if 'text' is absent
    if "text" not in df.columns:
        for alias in ("content", "article", "body", "news", "statement"):
            if alias in df.columns:
                df = df.rename(columns={alias: "text"})
                break

    # Map common label column aliases if 'label' is absent
    if "label" not in df.columns:
        for alias in ("class", "target", "category", "is_fake", "verdict"):
            if alias in df.columns:
                df = df.rename(columns={alias: "label"})
                break

    return df


def validate_and_clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate schema, handle missing values, remove duplicates, and normalize labels.

    Args:
        df: Raw loaded DataFrame.

    Returns:
        Tuple of (cleaned DataFrame, cleaning report dictionary).

    Raises:
        DatasetError: If required columns are missing or no valid rows remain.
    """
    df = _standardize_columns(df)
    initial_rows = len(df)

    if "text" not in df.columns and "title" not in df.columns:
        raise DatasetError(
            "Dataset must contain a 'text' (or 'content'/'article') or 'title' column. "
            f"Found columns: {list(df.columns)}"
        )
    if "label" not in df.columns:
        raise DatasetError(
            "Dataset must contain a 'label' column (or 'class'/'target'). "
            f"Found columns: {list(df.columns)}"
        )

    # Ensure standard optional columns exist
    if "title" not in df.columns:
        df["title"] = ""
    if "text" not in df.columns:
        df["text"] = ""
    if "subject" not in df.columns:
        df["subject"] = ""
    if "date" not in df.columns:
        df["date"] = ""

    # Drop rows with missing labels before normalization
    missing_label_count = int(df["label"].isna().sum())
    df = df.dropna(subset=["label"]).copy()

    # Normalize labels
    df["label"] = df["label"].apply(normalize_label)

    # Handle missing values in text fields
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df["subject"] = df["subject"].fillna("").astype(str).str.strip()
    df["date"] = df["date"].fillna("").astype(str).str.strip()

    # Combine title and text into a unified analysis field
    df["combined_text"] = (
        df["title"].where(df["title"] != "", "")
        + df.apply(
            lambda r: " " if (r["title"] and r["text"]) else "", axis=1
        )
        + df["text"]
    ).str.strip()

    # Remove rows where combined_text is empty or whitespace-only
    empty_text_mask = df["combined_text"].str.len() == 0
    empty_text_count = int(empty_text_mask.sum())
    df = df[~empty_text_mask].copy()

    # Remove duplicate articles based on combined_text
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["combined_text"]).reset_index(drop=True)
    duplicate_count = before_dedup - len(df)

    if df.empty:
        raise DatasetError("No valid rows remained after cleaning and deduplication.")

    # Keep consistent column order (preserving any extra columns at the end)
    primary_cols = ["title", "text", "combined_text", "subject", "date", "label"]
    extra_cols = [c for c in df.columns if c not in primary_cols]
    df = df[primary_cols + extra_cols]

    cleaning_report = {
        "initial_rows": initial_rows,
        "missing_labels_removed": missing_label_count,
        "empty_text_removed": empty_text_count,
        "duplicates_removed": duplicate_count,
        "final_rows": len(df),
    }
    return df, cleaning_report


def load_dataset(
    dataset_path: Optional[Path | str] = None,
    true_csv_path: Optional[Path | str] = None,
    fake_csv_path: Optional[Path | str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Load, validate, and clean a fake news dataset.

    Supports:
      1. A single CSV file containing a 'label' column (via `dataset_path`).
      2. A directory containing `True.csv` and `Fake.csv` (ISOT format).
      3. Explicit `true_csv_path` and `fake_csv_path`.

    If no arguments are provided, checks `config.DEFAULT_COMBINED_DATASET_PATH`
    and then `config.DEFAULT_TRUE_CSV_PATH` + `config.DEFAULT_FAKE_CSV_PATH`.

    Returns:
        Tuple of (cleaned DataFrame, dataset statistics dictionary).
    """
    raw_df: Optional[pd.DataFrame] = None
    source_desc: str = ""

    if true_csv_path is not None and fake_csv_path is not None:
        t_path = Path(true_csv_path)
        f_path = Path(fake_csv_path)
        df_true = _read_csv_safe(t_path)
        df_fake = _read_csv_safe(f_path)
        df_true["label"] = config.LABEL_REAL
        df_fake["label"] = config.LABEL_FAKE
        raw_df = pd.concat([df_true, df_fake], ignore_index=True)
        source_desc = f"{t_path.name} + {f_path.name}"
    elif dataset_path is not None:
        d_path = Path(dataset_path)
        if d_path.is_dir():
            t_path = d_path / "True.csv"
            f_path = d_path / "Fake.csv"
            if t_path.exists() and f_path.exists():
                return load_dataset(true_csv_path=t_path, fake_csv_path=f_path)
            combined = d_path / config.DEFAULT_COMBINED_DATASET_PATH.name
            if combined.exists():
                return load_dataset(dataset_path=combined)
            raise DatasetError(
                f"No recognized dataset CSVs found in directory: {d_path}"
            )
        raw_df = _read_csv_safe(d_path)
        source_desc = str(d_path)
    else:
        # Auto-discover in configured raw data directory
        if config.DEFAULT_COMBINED_DATASET_PATH.exists():
            raw_df = _read_csv_safe(config.DEFAULT_COMBINED_DATASET_PATH)
            source_desc = str(config.DEFAULT_COMBINED_DATASET_PATH)
        elif config.DEFAULT_TRUE_CSV_PATH.exists() and config.DEFAULT_FAKE_CSV_PATH.exists():
            return load_dataset(
                true_csv_path=config.DEFAULT_TRUE_CSV_PATH,
                fake_csv_path=config.DEFAULT_FAKE_CSV_PATH,
            )
        else:
            raise DatasetError(
                "No dataset found in data/raw/. Please download the ISOT Fake News Dataset "
                f"({config.DATASET_SOURCE_URL}) and place True.csv & Fake.csv (or "
                "fake_news_dataset.csv) in data/raw/."
            )

    cleaned_df, cleaning_report = validate_and_clean_dataframe(raw_df)
    stats = compute_dataset_statistics(cleaned_df, cleaning_report=cleaning_report, source=source_desc)
    return cleaned_df, stats


def compute_dataset_statistics(
    df: pd.DataFrame,
    cleaning_report: Optional[Dict[str, Any]] = None,
    source: str = "",
) -> Dict[str, Any]:
    """Compute class distribution and text length statistics for a cleaned dataset."""
    class_counts = df["label"].value_counts().to_dict()
    total = len(df)
    class_distribution = {
        label: {
            "count": int(count),
            "percentage": round((count / total) * 100.0, 2) if total > 0 else 0.0,
        }
        for label, count in class_counts.items()
    }

    word_counts = df["combined_text"].str.split().str.len()
    char_counts = df["combined_text"].str.len()

    subjects = (
        df["subject"].replace("", pd.NA).dropna().value_counts().to_dict()
        if "subject" in df.columns
        else {}
    )

    stats: Dict[str, Any] = {
        "source": source,
        "total_samples": int(total),
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "class_distribution": class_distribution,
        "word_count_stats": {
            "mean": round(float(word_counts.mean()), 2),
            "median": round(float(word_counts.median()), 2),
            "min": int(word_counts.min()),
            "max": int(word_counts.max()),
        },
        "char_count_stats": {
            "mean": round(float(char_counts.mean()), 2),
            "median": round(float(char_counts.median()), 2),
            "min": int(char_counts.min()),
            "max": int(char_counts.max()),
        },
        "subjects": {str(k): int(v) for k, v in subjects.items()},
    }
    if cleaning_report is not None:
        stats["cleaning_report"] = cleaning_report
    return stats


def save_processed_dataset(
    df: pd.DataFrame,
    stats: Dict[str, Any],
    output_csv: Path = config.PROCESSED_DATASET_PATH,
    stats_json: Path = config.DATASET_STATS_PATH,
) -> None:
    """Persist cleaned dataset and dataset statistics JSON."""
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    stats_json.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_csv, index=False, encoding="utf-8")
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    logger.info("Saved processed dataset (%d rows) to %s", len(df), output_csv)

