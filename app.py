"""Streamlit web application for the Fake News Detector."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from dashboard.components import (
    inject_custom_css,
    render_header,
    render_image_if_exists,
    render_metric_card,
    render_prediction_result,
)
from src.predict import (
    InvalidInputError,
    ModelLoadError,
    load_metadata,
    load_model,
    predict_news,
)

st.set_page_config(
    page_title="FAKE NEWS DETECTOR",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_cached_model(expected_sha256: Optional[str] = None):
    """Load and cache the persisted Scikit-learn Pipeline with integrity check."""
    return load_model(config.MODEL_PATH, expected_sha256=expected_sha256)


@st.cache_data(show_spinner=False)
def get_cached_metadata() -> Dict[str, Any]:
    """Load and cache the saved model metadata JSON."""
    return load_metadata(config.MODEL_METADATA_PATH)


def _try_load_artifacts() -> tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """Attempt to load metadata and integrity-verified model without crashing the UI."""
    try:
        metadata = get_cached_metadata()
        model = get_cached_model(expected_sha256=metadata.get("model_sha256"))
        return model, metadata, None
    except ModelLoadError as exc:
        return None, None, str(exc)


def render_home_page(model: Optional[Any], metadata: Optional[Dict[str, Any]], load_error: Optional[str]) -> None:
    """Render Section A: Home Dashboard."""
    st.subheader("System Overview")
    st.write(
        "This application analyzes news articles and headlines using Natural Language Processing (NLP) "
        "and supervised Machine Learning to classify linguistic patterns as **REAL** or **FAKE**."
    )

    if load_error or metadata is None:
        st.error(f"System Status: Model artifacts unavailable — {load_error}")
        st.info("Run `python -m src.train` from the project root to train and persist the model.")
        return

    ds_stats = metadata["dataset_stats"]
    split_info = metadata["split_info"]
    best_metrics = metadata["best_model_metrics"]
    class_counts = ds_stats["class_counts"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("System Status", "🟢 Operational" if model is not None else "🔴 Offline")
    with col2:
        render_metric_card("Training Samples", f"{split_info['train_samples']:,}")
    with col3:
        render_metric_card("Total Cleaned Corpus", f"{ds_stats['total_samples']:,}")
    with col4:
        render_metric_card("Selected ML Model", metadata["selected_model"])

    st.markdown("### Selected Model Performance (Test Set)")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Accuracy", f"{best_metrics['accuracy'] * 100:.2f}%")
    with m2:
        render_metric_card("Precision", f"{best_metrics['precision'] * 100:.2f}%")
    with m3:
        render_metric_card("Recall", f"{best_metrics['recall'] * 100:.2f}%")
    with m4:
        render_metric_card("F1-Score", f"{best_metrics['f1_score'] * 100:.2f}%")

    st.markdown("### Dataset Class Distribution")
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        render_image_if_exists(
            config.EVALUATION_REPORTS_DIR / "class_distribution.png",
            "REAL vs FAKE Article Distribution",
        )
    with c_right:
        real_count = class_counts.get(config.LABEL_REAL, 0)
        fake_count = class_counts.get(config.LABEL_FAKE, 0)
        total = ds_stats["total_samples"]
        st.markdown("#### Corpus Breakdown")
        st.write(f"- **Source:** {ds_stats.get('source', 'N/A')}")
        st.write(f"- **REAL Articles:** {real_count:,} ({real_count / total * 100:.2f}%)")
        st.write(f"- **FAKE Articles:** {fake_count:,} ({fake_count / total * 100:.2f}%)")
        st.write(f"- **Train / Test Split:** {split_info['train_samples']:,} / {split_info['test_samples']:,} (Stratified)")
        st.write(f"- **TF-IDF Vocabulary:** {metadata['tfidf_params']['vocabulary_size']:,} n-grams")
        st.warning(
            "Disclaimer: Predictions reflect statistical patterns learned from the training dataset, "
            "not independent fact-checking."
        )


def render_analysis_page(model: Optional[Any], metadata: Optional[Dict[str, Any]], load_error: Optional[str]) -> None:
    """Render Section B: News Analysis."""
    st.subheader("Analyze a News Article")
    st.write("Paste a news article (and optional headline) below to classify its linguistic pattern.")

    if load_error or model is None:
        st.error(f"Cannot run analysis: {load_error}")
        return

    if "article_title" not in st.session_state:
        st.session_state["article_title"] = ""
    if "article_body" not in st.session_state:
        st.session_state["article_body"] = ""

    def _clear_inputs() -> None:
        st.session_state["article_title"] = ""
        st.session_state["article_body"] = ""

    st.text_input(
        "News Article Title (Optional)",
        key="article_title",
        placeholder="Enter the headline or title of the article...",
    )
    st.text_area(
        "News Article Text",
        key="article_body",
        height=240,
        placeholder="Paste the full news article text here...",
    )

    btn_col1, btn_col2, _ = st.columns([1.2, 1, 5])
    with btn_col1:
        analyze_clicked = st.button("Analyze News", type="primary", width="stretch")
    with btn_col2:
        st.button("Clear", on_click=_clear_inputs, width="stretch")

    if analyze_clicked:
        try:
            with st.spinner("Preprocessing text and running model inference..."):
                result = predict_news(
                    text=st.session_state["article_body"],
                    title=st.session_state["article_title"],
                    model=model,
                    metadata=metadata,
                )
            render_prediction_result(result)
        except InvalidInputError as exc:
            st.warning(str(exc))
        except ModelLoadError as exc:
            st.error(str(exc))


def render_performance_page(metadata: Optional[Dict[str, Any]], load_error: Optional[str]) -> None:
    """Render Section C: Model Performance."""
    st.subheader("Model Evaluation & Comparison")

    if load_error or metadata is None:
        st.error(f"Evaluation metadata unavailable: {load_error}")
        return

    best_metrics = metadata["best_model_metrics"]
    comparison = metadata["model_comparison"]
    ds_stats = metadata["dataset_stats"]
    split_info = metadata["split_info"]

    st.markdown(f"#### Selected Best Model: `{metadata['selected_model']}`")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Accuracy", f"{best_metrics['accuracy']:.4f}")
    with c2:
        render_metric_card("Precision", f"{best_metrics['precision']:.4f}")
    with c3:
        render_metric_card("Recall", f"{best_metrics['recall']:.4f}")
    with c4:
        render_metric_card("F1-Score", f"{best_metrics['f1_score']:.4f}")

    st.markdown("#### Classifier Comparison Table (Identical Stratified Test Set)")
    comp_df = pd.DataFrame(
        [
            {
                "Model": r["model_name"],
                "Accuracy": r["accuracy"],
                "Precision": r["precision"],
                "Recall": r["recall"],
                "F1-Score": r["f1_score"],
                "ROC-AUC": r["roc_auc"] if r["roc_auc"] is not None else "N/A",
            }
            for r in comparison
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        render_image_if_exists(
            config.EVALUATION_REPORTS_DIR / "model_comparison.png",
            "Model Comparison (Accuracy, Precision, Recall, F1-Score)",
        )
    with col_b:
        render_image_if_exists(
            config.EVALUATION_REPORTS_DIR / "confusion_matrix_best.png",
            f"Confusion Matrix — {metadata['selected_model']}",
        )

    col_c, col_d = st.columns(2)
    with col_c:
        render_image_if_exists(
            config.EVALUATION_REPORTS_DIR / "roc_curve.png",
            "ROC Curves (Test Set)",
        )
    with col_d:
        st.markdown("#### Error Analysis: False Positives vs. False Negatives")
        st.write(
            f"- **False Positives (FAKE labeled as REAL):** `{best_metrics['fp_fake_as_real']:,}` — "
            "Misinformation is mistakenly presented as likely authentic."
        )
        st.write(
            f"- **False Negatives (REAL labeled as FAKE):** `{best_metrics['fn_real_as_fake']:,}` — "
            "Legitimate journalism is wrongly flagged as fake. In automated moderation or ranking, "
            "false negatives can cause wrongful suppression of factual reporting and erode trust in "
            "both credible news outlets and the detection system."
        )
        st.markdown("#### Training Dataset Information")
        st.write(f"- **Dataset Source:** {ds_stats.get('source', 'N/A')}")
        st.write(f"- **Total Valid Articles:** {ds_stats['total_samples']:,}")
        st.write(f"- **Duplicates Removed:** {ds_stats.get('cleaning_report', {}).get('duplicates_removed', 0):,}")
        st.write(f"- **Stratified Split:** {split_info['train_samples']:,} train / {split_info['test_samples']:,} test")

    st.markdown("#### Detailed Classification Report (Selected Model)")
    report_dict = best_metrics.get("classification_report", {})
    report_rows = []
    for key in (config.LABEL_FAKE, config.LABEL_REAL, "macro avg", "weighted avg"):
        if key in report_dict and isinstance(report_dict[key], dict):
            entry = report_dict[key]
            report_rows.append(
                {
                    "Class / Average": key,
                    "Precision": round(float(entry["precision"]), 4),
                    "Recall": round(float(entry["recall"]), 4),
                    "F1-Score": round(float(entry["f1-score"]), 4),
                    "Support": int(entry["support"]),
                }
            )
    if report_rows:
        st.dataframe(pd.DataFrame(report_rows), width="stretch", hide_index=True)

    with st.expander("View Full Classification Reports for All Evaluated Models"):
        for r in comparison:
            st.markdown(f"**{r['model_name']}**")
            st.code(r.get("classification_report_text", ""), language="text")


def render_about_page() -> None:
    """Render Section D: About Project."""
    st.subheader("About This Project")

    st.markdown(
        """
        ### Problem Statement
        The rapid spread of online misinformation makes automated screening tools valuable for
        flagging suspicious news content. This project frames fake news detection as a supervised
        binary text classification problem (**REAL** vs. **FAKE**).

        ### Project Motivation
        Build a reproducible, transparent, end-to-end NLP & Machine Learning application that
        combines clean software architecture with rigorous evaluation and honest uncertainty reporting.

        ### Technologies Used
        - **Language & Core:** Python 3, Pandas, NumPy
        - **NLP & ML:** NLTK (tokenization, stopwords, WordNet lemmatization), Scikit-learn (TF-IDF, Logistic Regression, Multinomial Naive Bayes, Linear SVM)
        - **Persistence & Visualization:** Joblib, Matplotlib, Seaborn
        - **Web Interface:** Streamlit

        ### NLP Methodology
        1. **Cleaning & Normalization:** HTML tag removal, URL/email removal, Unicode accent folding, lowercase normalization, and whitespace cleanup.
        2. **Tokenization & Lemmatization:** Word tokenization, English stopword removal, and WordNet lemmatization—encapsulated in a Scikit-learn `TextPreprocessor` transformer so training and inference are identical.
        3. **Feature Extraction:** `TfidfVectorizer` with unigrams & bigrams (`ngram_range=(1, 2)`), sublinear TF scaling, and `min_df`/`max_df` filtering—fit strictly on training data to prevent leakage.

        ### Machine Learning Algorithms Compared
        - **Logistic Regression:** Linear model outputting calibrated-style class probabilities via the logistic function.
        - **Multinomial Naive Bayes:** Probabilistic generative baseline well-suited for high-dimensional sparse TF-IDF counts.
        - **Linear Support Vector Machine (LinearSVC):** Maximum-margin linear classifier effective on high-dimensional text vectors.

        ### Project Limitations
        - **Not a Fact-Checker:** The model classifies *writing style, vocabulary, and statistical n-gram patterns* learned from historical training data—it does **not** verify factual claims against external knowledge bases.
        - **Domain & Temporal Bias:** Performance reflects the topics, publishers, and time period of the ISOT training corpus; unseen domains, satire, or breaking-news phrasing may reduce accuracy.
        """
    )


def main() -> None:
    """Main Streamlit application entry point."""
    inject_custom_css()
    render_header()

    model, metadata, load_error = _try_load_artifacts()

    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio(
            "Select Section",
            ["Home Dashboard", "News Analysis", "Model Performance", "About Project"],
            label_visibility="collapsed",
        )
        st.divider()
        if metadata is not None:
            st.caption(f"**Active Model:** {metadata['selected_model']}")
            st.caption(f"**Corpus Size:** {metadata['dataset_stats']['total_samples']:,} articles")
        else:
            st.caption("**Status:** Model not trained yet")

    if page == "Home Dashboard":
        render_home_page(model, metadata, load_error)
    elif page == "News Analysis":
        render_analysis_page(model, metadata, load_error)
    elif page == "Model Performance":
        render_performance_page(metadata, load_error)
    elif page == "About Project":
        render_about_page()


if __name__ == "__main__":
    main()

