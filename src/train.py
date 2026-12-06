"""Reproducible training, model comparison, evaluation, and persistence pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from src.data_loader import load_dataset, save_processed_dataset
from src.evaluation import (
    evaluate_classifier,
    plot_class_distribution,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curves,
    save_evaluation_reports,
)
from src.feature_extraction import build_tfidf_vectorizer
from src.predict import compute_file_sha256
from src.preprocessing import TextPreprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_candidate_models(random_state: int = config.RANDOM_STATE) -> Dict[str, Any]:
    """Instantiate the three candidate classifiers with reproducible seeds."""
    lr_params = {**config.LOGISTIC_REGRESSION_PARAMS, "random_state": random_state}
    svm_params = {**config.LINEAR_SVC_PARAMS, "random_state": random_state}
    return {
        "Logistic Regression": LogisticRegression(**lr_params),
        "Multinomial Naive Bayes": MultinomialNB(**config.MULTINOMIAL_NB_PARAMS),
        "Linear Support Vector Machine": LinearSVC(**svm_params),
    }


def _extract_scores(clf: Any, X_test: Any) -> Optional[np.ndarray]:
    """Extract continuous scores for ROC curve / AUC if supported by the classifier."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X_test)[:, 1]
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X_test)
    return None


def train_and_evaluate(
    dataset_path: Optional[Path | str] = None,
    true_csv_path: Optional[Path | str] = None,
    fake_csv_path: Optional[Path | str] = None,
    model_output_path: Path = config.MODEL_PATH,
    metadata_output_path: Path = config.MODEL_METADATA_PATH,
    reports_dir: Path = config.EVALUATION_REPORTS_DIR,
    processed_data_dir: Optional[Path] = config.PROCESSED_DATA_DIR,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Execute the full training, comparison, evaluation, and persistence workflow."""
    logger.info("Loading and validating dataset...")
    df, dataset_stats = load_dataset(
        dataset_path=dataset_path,
        true_csv_path=true_csv_path,
        fake_csv_path=fake_csv_path,
    )
    if save_artifacts and processed_data_dir is not None:
        proc_dir = Path(processed_data_dir)
        save_processed_dataset(
            df,
            dataset_stats,
            output_csv=proc_dir / config.PROCESSED_DATASET_PATH.name,
            stats_json=proc_dir / config.DATASET_STATS_PATH.name,
        )

    X = df["combined_text"].tolist()
    y = df["label"].map(config.LABEL_TO_INT).to_numpy(dtype=int)

    logger.info(
        "Performing stratified train/test split (test_size=%.2f, random_state=%d)...",
        test_size,
        random_state,
    )
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    logger.info("Preprocessing %d training and %d test articles...", len(X_train_raw), len(X_test_raw))
    preprocessor = TextPreprocessor()
    preprocessor.fit(X_train_raw)
    X_train_clean = preprocessor.transform(X_train_raw)
    X_test_clean = preprocessor.transform(X_test_raw)

    logger.info("Fitting TF-IDF vectorizer strictly on training data...")
    vectorizer = build_tfidf_vectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train_clean)
    X_test_tfidf = vectorizer.transform(X_test_clean)
    vocab_size = len(vectorizer.vocabulary_)
    logger.info("TF-IDF vocabulary size: %d features", vocab_size)

    candidates = build_candidate_models(random_state=random_state)
    evaluation_results: List[Dict[str, Any]] = []
    roc_inputs: List[Dict[str, Any]] = []
    trained_classifiers: Dict[str, Any] = {}

    for name, clf in candidates.items():
        logger.info("Training %s...", name)
        clf.fit(X_train_tfidf, y_train)
        y_pred = clf.predict(X_test_tfidf)
        y_score = _extract_scores(clf, X_test_tfidf)

        metrics = evaluate_classifier(name, y_test, y_pred, y_score=y_score)
        evaluation_results.append(metrics)
        roc_inputs.append({"model_name": name, "y_score": y_score})
        trained_classifiers[name] = clf

        logger.info(
            "%s -> Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f",
            name,
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
        )

    # Select best model dynamically by (F1-score, Accuracy)
    best_metrics = max(evaluation_results, key=lambda r: (r["f1_score"], r["accuracy"]))
    best_model_name = best_metrics["model_name"]
    best_clf = trained_classifiers[best_model_name]
    logger.info("Selected best model: %s (F1=%.4f, Acc=%.4f)", best_model_name, best_metrics["f1_score"], best_metrics["accuracy"])

    # Assemble end-to-end Pipeline so training & inference preprocessing are identical
    best_pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("tfidf", vectorizer),
            ("classifier", best_clf),
        ]
    )

    supports_proba = hasattr(best_clf, "predict_proba")
    supports_decision = hasattr(best_clf, "decision_function")

    metadata: Dict[str, Any] = {
        "selected_model": best_model_name,
        "supports_predict_proba": supports_proba,
        "supports_decision_function": supports_decision,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_stats": dataset_stats,
        "split_info": {
            "train_samples": int(len(X_train_raw)),
            "test_samples": int(len(X_test_raw)),
            "test_size": test_size,
            "random_state": random_state,
            "stratified": True,
        },
        "tfidf_params": {
            "max_features": config.TFIDF_MAX_FEATURES,
            "ngram_range": list(config.TFIDF_NGRAM_RANGE),
            "min_df": config.TFIDF_MIN_DF,
            "max_df": config.TFIDF_MAX_DF,
            "sublinear_tf": config.TFIDF_SUBLINEAR_TF,
            "vocabulary_size": vocab_size,
        },
        "best_model_metrics": best_metrics,
        "model_comparison": evaluation_results,
    }

    if save_artifacts:
        model_output_path = Path(model_output_path)
        metadata_output_path = Path(metadata_output_path)
        reports_dir = Path(reports_dir)

        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_output_path.parent.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_pipeline, model_output_path)
        model_sha256 = compute_file_sha256(model_output_path)
        sidecar_path = Path(f"{model_output_path}.sha256")
        sidecar_path.write_text(f"{model_sha256}\n", encoding="utf-8")
        metadata["model_sha256"] = model_sha256
        logger.info("Saved trained pipeline to %s (SHA-256: %s)", model_output_path, model_sha256[:16])

        with open(metadata_output_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Saved model metadata to %s", metadata_output_path)

        # Generate evaluation visualizations & reports
        plot_class_distribution(
            dataset_stats["class_counts"],
            output_path=reports_dir / "class_distribution.png",
        )
        plot_model_comparison(
            evaluation_results,
            output_path=reports_dir / "model_comparison.png",
        )
        plot_confusion_matrix(
            best_metrics["confusion_matrix"],
            model_name=best_model_name,
            output_path=reports_dir / "confusion_matrix_best.png",
        )
        plot_roc_curves(
            roc_inputs,
            y_true=y_test,
            output_path=reports_dir / "roc_curve.png",
        )

        eval_payload = {
            "selected_model": best_model_name,
            "test_samples": int(len(X_test_raw)),
            "models": evaluation_results,
        }
        save_evaluation_reports(
            eval_payload,
            json_path=reports_dir / "evaluation_report.json",
            md_path=reports_dir / "evaluation_report.md",
        )

    return {
        "pipeline": best_pipeline,
        "metadata": metadata,
    }


def main() -> None:
    """CLI entry point for training the Fake News Detection models."""
    parser = argparse.ArgumentParser(description="Train and evaluate Fake News Detection models.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to CSV dataset or directory.")
    parser.add_argument("--test-size", type=float, default=config.TEST_SIZE, help="Test split fraction.")
    parser.add_argument("--random-state", type=int, default=config.RANDOM_STATE, help="Random seed.")
    args = parser.parse_args()

    train_and_evaluate(
        dataset_path=args.dataset,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
