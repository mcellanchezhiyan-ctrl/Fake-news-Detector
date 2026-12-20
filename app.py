"""Streamlit web application for the Fake News Detector (Hybrid ML + 10-Source Web Agent)."""

from __future__ import annotations

import html
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

import config
from dashboard.components import (
    inject_custom_css,
    render_header,
    render_hybrid_result,
    render_image_if_exists,
    render_metric_card,
    render_token_stream,
    render_web_screening_panel,
    render_workflow_diagram,
)
from src.hybrid_analyzer import analyze_news_hybrid
from src.predict import (
    InvalidInputError,
    ModelLoadError,
    load_metadata,
    load_model,
)
from src.workflow_tracer import trace_pipeline

st.set_page_config(
    page_title="FAKE NEWS DETECTOR",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="collapsed",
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


def render_verify_tab(
    model: Optional[Any],
    metadata: Optional[Dict[str, Any]],
    load_error: Optional[str],
) -> None:
    """Render the primary website-style News Verification & Analysis search view."""
    if load_error or model is None:
        st.error(f"Local ML model unavailable: {load_error}")
        st.info("Run `python -m src.train` from the project root to train and persist the model.")

    if "query_headline" not in st.session_state:
        st.session_state["query_headline"] = ""
    if "query_article_body" not in st.session_state:
        st.session_state["query_article_body"] = ""
    if "last_hybrid_result" not in st.session_state:
        st.session_state["last_hybrid_result"] = None

    def _set_example(headline: str, body: str = "") -> None:
        st.session_state["query_headline"] = headline
        st.session_state["query_article_body"] = body

    def _clear_inputs() -> None:
        st.session_state["query_headline"] = ""
        st.session_state["query_article_body"] = ""
        st.session_state["last_hybrid_result"] = None

    st.markdown("### 🔍 Check a News Claim, Headline, or Full Article")
    st.caption(
        "Type any news query (e.g., movie rumor, breaking world news, tech announcement) or paste a full "
        "article. The system runs both the trained NLP/ML model and live screening across 10 predefined trusted sources."
    )

    st.text_input(
        "News Query or Headline",
        key="query_headline",
        placeholder="e.g., Thor will not return in Avengers: Secret Wars",
    )

    with st.expander("Optional: Paste Full News Article Text (for deeper linguistic analysis)", expanded=False):
        st.text_area(
            "Full Article Text",
            key="query_article_body",
            height=190,
            placeholder="Paste the full body of the news article here (optional if you entered a headline/query above)...",
            label_visibility="collapsed",
        )

    opt_col, btn_col1, btn_col2 = st.columns([3.2, 1.3, 0.9])
    with opt_col:
        enable_web = st.checkbox(
            f"Enable Live Web Screening across all {len(config.TRUSTED_NEWS_SOURCES)} Trusted Sources",
            value=True,
        )
    with btn_col1:
        verify_clicked = st.button("Verify & Analyze", type="primary", width="stretch")
    with btn_col2:
        st.button("Clear", on_click=_clear_inputs, width="stretch")

    # Quick one-click examples like a modern news verification website
    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        st.button(
            "🎬 Try Movie Rumor Example",
            on_click=_set_example,
            args=("Thor will not return in Avengers: Secret Wars", ""),
            width="stretch",
        )
    with ex2:
        st.button(
            "🏦 Try Real Finance News Example",
            on_click=_set_example,
            args=("Bank of England keeps interest rates on hold in December decision", ""),
            width="stretch",
        )
    with ex3:
        st.button(
            "🚨 Try Viral Hoax Example",
            on_click=_set_example,
            args=(
                "SHOCKING: Secret leaked video proves Big Pharma banned miracle lemon cure for all cancers overnight!",
                "",
            ),
            width="stretch",
        )

    if verify_clicked:
        headline_val = st.session_state["query_headline"].strip()
        body_val = st.session_state["query_article_body"].strip()
        # Support either headline-only query, body-only article, or headline + body
        primary_query = body_val if body_val else headline_val
        optional_title = headline_val if body_val else ""

        try:
            spinner_msg = (
                f"Screening {len(config.TRUSTED_NEWS_SOURCES)} trusted news sources & running ML analysis..."
                if enable_web
                else "Running ML linguistic analysis..."
            )
            with st.spinner(spinner_msg):
                result = analyze_news_hybrid(
                    query=primary_query,
                    title=optional_title,
                    model=model,
                    metadata=metadata,
                    enable_web_verification=enable_web,
                )
            st.session_state["last_hybrid_result"] = result
        except InvalidInputError as exc:
            st.warning(str(exc))
            st.session_state["last_hybrid_result"] = None
        except ModelLoadError as exc:
            st.error(str(exc))
            st.session_state["last_hybrid_result"] = None

    if st.session_state["last_hybrid_result"] is not None:
        render_hybrid_result(st.session_state["last_hybrid_result"])


def render_trusted_sources_tab() -> None:
    """Render the predefined 10 Trusted News Sources directory & methodology."""
    st.subheader(f"Predefined Trusted Sources Registry ({len(config.TRUSTED_NEWS_SOURCES)} Sources)")
    st.write(
        "Whenever you submit a news claim or article, our live web screening agent queries **all 10 predefined "
        "high-authority outlets** concurrently across Global News, Entertainment/Film, Tech, and Fact-Checking, "
        "extracts article snippets, and evaluates whether reputable reporting corroborates or contradicts the claim."
    )

    sources = config.TRUSTED_NEWS_SOURCES
    for i in range(0, len(sources), 2):
        cols = st.columns(2)
        for col, src in zip(cols, sources[i : i + 2]):
            with col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span style="font-size:1.05rem; font-weight:700; color:#F0F6FC;">
                                {html.escape(src['name'])}
                            </span>
                            <span class="status-chip">{html.escape(src['category'])}</span>
                        </div>
                        <div style="margin-top:0.4rem; color:#8B949E; font-size:0.88rem;">
                            Domain: <code>{html.escape(src['domain'])}</code> &nbsp;|&nbsp;
                            <a href="{html.escape(src['homepage'], quote=True)}" target="_blank"
                               rel="noopener noreferrer" style="color:#58A6FF;">Visit Site ↗</a>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown("### How the Web Screening Agent Prevents ML Errors")
    st.markdown(
        """
        1. **Smart Query Extraction:** Distills headlines or long articles into key entities and strips negation terms when searching so both confirming and refuting reports are retrieved.
        2. **10-Source Concurrent Retrieval:** Queries structured site-scoped RSS feeds across all 10 trusted domains in parallel, then politely scrapes lead paragraphs via `BeautifulSoup` from top matched trusted URLs.
        3. **Relevance & Stance Evaluation:** Filters out coincidental matches and checks debunk language (`hoax`, `false`, `denied`, `Snopes`) plus negation/polarity conflicts (e.g., claim says *"will not return"* while trusted outlets report *"confirmed to return"*).
        4. **Transparent Hybrid Fusion:** Rectifies single-model ML errors when independent trusted outlets strongly corroborate or contradict a claim, while keeping both ML and Web evidence visible side by side.
        """
    )


def render_performance_tab(
    model: Optional[Any],
    metadata: Optional[Dict[str, Any]],
    load_error: Optional[str],
) -> None:
    """Render Model Performance, Corpus Statistics, Charts, and Classification Reports."""
    st.subheader("ML Model Performance & Training Corpus")

    if load_error or metadata is None:
        st.error(f"Evaluation metadata unavailable: {load_error}")
        st.info("Run `python -m src.train` from the project root to train and evaluate the models.")
        return

    ds_stats = metadata["dataset_stats"]
    split_info = metadata["split_info"]
    best_metrics = metadata["best_model_metrics"]
    comparison = metadata["model_comparison"]
    class_counts = ds_stats["class_counts"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("ML Status", "🟢 Operational" if model is not None else "🔴 Offline")
    with k2:
        render_metric_card("Training Samples", f"{split_info['train_samples']:,}")
    with k3:
        render_metric_card("Cleaned Corpus", f"{ds_stats['total_samples']:,}")
    with k4:
        render_metric_card("Selected Model", metadata["selected_model"])

    st.markdown(f"#### Selected Best Model Metrics (`{metadata['selected_model']}` — Test Set)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Accuracy", f"{best_metrics['accuracy'] * 100:.2f}%")
    with c2:
        render_metric_card("Precision", f"{best_metrics['precision'] * 100:.2f}%")
    with c3:
        render_metric_card("Recall", f"{best_metrics['recall'] * 100:.2f}%")
    with c4:
        render_metric_card("F1-Score", f"{best_metrics['f1_score'] * 100:.2f}%")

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
            config.EVALUATION_REPORTS_DIR / "class_distribution.png",
            "Dataset Class Distribution (REAL vs FAKE)",
        )
    with col_d:
        render_image_if_exists(
            config.EVALUATION_REPORTS_DIR / "roc_curve.png",
            "ROC Curves (Test Set)",
        )

    st.markdown("#### Error Analysis & Corpus Breakdown")
    e1, e2 = st.columns(2)
    with e1:
        st.write(
            f"- **False Positives (FAKE labeled as REAL):** `{best_metrics['fp_fake_as_real']:,}` — "
            "Misinformation mistakenly classified as authentic."
        )
        st.write(
            f"- **False Negatives (REAL labeled as FAKE):** `{best_metrics['fn_real_as_fake']:,}` — "
            "Legitimate journalism wrongly flagged as fake; our 10-source trusted web screening layer "
            "directly mitigates this failure mode on live news queries."
        )
    with e2:
        real_count = class_counts.get(config.LABEL_REAL, 0)
        fake_count = class_counts.get(config.LABEL_FAKE, 0)
        total = ds_stats["total_samples"]
        st.write(f"- **Dataset:** {config.DATASET_SOURCE_NAME}")
        st.write(f"- **REAL / FAKE Split:** {real_count:,} ({real_count / total * 100:.2f}%) / {fake_count:,} ({fake_count / total * 100:.2f}%)")
        st.write(f"- **Train / Test Split:** {split_info['train_samples']:,} / {split_info['test_samples']:,} (Stratified)")
        st.write(f"- **TF-IDF Vocabulary:** {metadata['tfidf_params']['vocabulary_size']:,} unigrams & bigrams")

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


def render_workflow_tab(
    model: Optional[Any],
    metadata: Optional[Dict[str, Any]],
    load_error: Optional[str],
) -> None:
    """Render the interactive Step-by-Step Workflow Explorer page."""
    st.subheader("⚙️ How It Works — Interactive Pipeline Explorer")
    st.write(
        "Enter any news headline or sentence below to watch every stage of the pipeline execute live: "
        "**text normalization, word tokenization, WordNet lemmatization, TF-IDF vectorization, "
        "Linear SVM scoring math, and 10-source trusted website screening**."
    )

    render_workflow_diagram()

    if load_error or model is None:
        st.error(f"Trained model unavailable: {load_error}")
        return

    default_sample = (
        "WASHINGTON (Reuters) - Bank of England keeps interest rates on hold in December decision "
        "as policymakers review inflation data."
    )
    if "trace_input_text" not in st.session_state:
        st.session_state["trace_input_text"] = default_sample

    def _load_trace_sample(sample: str) -> None:
        st.session_state["trace_input_text"] = sample
        st.session_state.pop("last_trace", None)

    s1, s2, s3 = st.columns(3)
    with s1:
        st.button(
            "🎬 Movie Rumor Trace",
            on_click=_load_trace_sample,
            args=("Thor will not return in Avengers: Secret Wars according to viral social posts!",),
            width="stretch",
        )
    with s2:
        st.button(
            "🏦 Reuters Dateline Trace",
            on_click=_load_trace_sample,
            args=(default_sample,),
            width="stretch",
        )
    with s3:
        st.button(
            "🚨 Clickbait Hoax Trace",
            on_click=_load_trace_sample,
            args=(
                "SHOCKING! Watch this leaked video proving Big Pharma banned a miracle cure! "
                "Featured image via Getty Images https://fake-hoax.example.com",
            ),
            width="stretch",
        )

    st.text_area(
        "Sample News Text to Trace Step-by-Step",
        key="trace_input_text",
        height=95,
    )

    c_opt, c_btn = st.columns([2.8, 1.2])
    with c_opt:
        run_live_web = st.checkbox(
            "Also execute Live 10-Source Trusted Web Screening in Stage 5 (takes ~2-4s)",
            value=False,
        )
    with c_btn:
        trace_clicked = st.button("Run Step-by-Step Trace", type="primary", width="stretch")

    # Auto-render trace on first open (fast offline NLP+ML trace) or whenever button is clicked
    if trace_clicked or "last_trace" not in st.session_state:
        try:
            with st.spinner("Tracing tokenization, TF-IDF, ML scoring, and web screening..."):
                st.session_state["last_trace"] = trace_pipeline(
                    text=st.session_state["trace_input_text"],
                    model=model,
                    metadata=metadata,
                    run_live_web=run_live_web,
                )
        except InvalidInputError as exc:
            st.warning(str(exc))
            return

    trace = st.session_state.get("last_trace")
    if not trace:
        return

    # --- STAGE 1: Normalization & Artifact Stripping ---
    st.markdown("---")
    st.markdown("### Stage 1 · Text Normalization & Source-Artifact Stripping")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Raw Input Text**")
        st.code(trace["raw_text"], language="text")
    with col2:
        st.markdown("**After HTML/URL/Dateline Cleaning & Lowercasing**")
        st.code(trace["normalized_text"] or "(empty)", language="text")

    # --- STAGE 2: Tokenization, Stopword Removal & Lemmatization ---
    st.markdown("---")
    st.markdown("### Stage 2 · Word Tokenization, Filtering & WordNet Lemmatization")
    t1, t2, t3 = st.columns(3)
    with t1:
        render_metric_card("Raw Tokens", str(len(trace["raw_tokens"])))
    with t2:
        render_metric_card("Removed (Stopwords / Artifacts)", str(len(trace["removed_tokens"])))
    with t3:
        render_metric_card("Final Lemmatized Tokens", str(len(trace["lemmatization_pairs"])))

    st.markdown("**Token Filtering Visualization**")
    render_token_stream(trace["raw_tokens"], trace["removed_tokens"])

    changed_lemmas = [p for p in trace["lemmatization_pairs"] if p["changed"]]
    if changed_lemmas:
        st.markdown("**WordNet Lemmatization Examples (Words Reduced to Base Form)**")
        lemma_pills = "".join(
            f'<span class="tok-pill tok-lemma">{html.escape(p["token"])} → {html.escape(p["lemma"])}</span>'
            for p in changed_lemmas
        )
        st.markdown(lemma_pills, unsafe_allow_html=True)

    st.markdown("**Final Cleaned Token String Passed to TF-IDF**")
    st.code(trace["cleaned_text"] or "(empty)", language="text")

    # --- STAGE 3: TF-IDF Vectorization ---
    st.markdown("---")
    st.markdown("### Stage 3 · TF-IDF Feature Extraction (Unigrams & Bigrams)")
    tfidf_stats = trace["tfidf_stats"]
    v1, v2, v3, v4 = st.columns(4)
    with v1:
        render_metric_card("Trained Vocabulary", f"{tfidf_stats['vocabulary_size']:,}")
    with v2:
        render_metric_card("Matched Active N-Grams", str(tfidf_stats["matched_features"]))
    with v3:
        render_metric_card("N-Gram Range", f"({tfidf_stats['ngram_range'][0]}, {tfidf_stats['ngram_range'][1]})")
    with v4:
        render_metric_card("L2 Vector Norm", f"{tfidf_stats['l2_norm']:.4f}")

    st.caption(
        "Every input is mapped into a sparse 25,000-dimensional vector of unigrams (single words) "
        "and bigrams (two-word phrases), weighted by sublinear TF-IDF and L2-normalized to unit length."
    )

    # --- STAGE 4: ML Model Classification Math ---
    st.markdown("---")
    st.markdown(f"### Stage 4 · ML Classifier Decision Math (`{trace['selected_model']}`)")
    contributions = trace["feature_contributions"]
    score = trace["decision_score"]
    pred = trace["ml_prediction"]

    m_left, m_right = st.columns([1.15, 2.0])
    with m_left:
        render_metric_card("ML Prediction", pred)
        render_metric_card(
            "Computed Decision Score (w · x + b)",
            f"{score:+.4f}" if score is not None else "N/A",
        )
        render_metric_card("Intercept (b)", f"{trace['intercept']:.4f}")
    with m_right:
        st.markdown(
            """
            **How the Linear SVM Classifies Your Text:**
            - Each active TF-IDF feature $x_i$ is multiplied by its learned model weight $w_i$ (positive $w_i$ learned from REAL journalism, negative $w_i$ learned from FAKE/clickbait news).
            - All signed contributions are summed: $\\text{Score} = \\sum_i (w_i \\cdot x_i) + b$ (with $b = 0.0$ to avoid short-text intercept bias).
            - **Score > 0** → classified as **REAL**; **Score < 0** → classified as **FAKE**.
            """
        )

    if contributions:
        st.markdown("**Feature-by-Feature Contribution Breakdown (Top Active Unigrams & Bigrams)**")
        contrib_df = pd.DataFrame(
            [
                {
                    "N-Gram Feature": c["feature"],
                    "Type": c["ngram_type"],
                    "TF-IDF Weight (x_i)": c["tfidf_weight"],
                    "Learned SVM Weight (w_i)": c["model_weight"],
                    "Contribution (w_i × x_i)": c["contribution"],
                    "Pushes Toward": c["direction"],
                }
                for c in contributions[:20]
            ]
        )
        st.dataframe(contrib_df, width="stretch", hide_index=True)
    else:
        st.info("No words in the input matched the trained TF-IDF vocabulary.")

    # --- STAGE 5: Multi-Website Trusted Source Screening ---
    st.markdown("---")
    st.markdown(f"### Stage 5 · Multi-Website Trusted Screening ({len(config.TRUSTED_NEWS_SOURCES)} Sources) & Hybrid Fusion")
    st.markdown(
        f"**Distilled Search Query Sent to Trusted Websites:** `{trace['extracted_search_query']}`"
    )
    st.caption(
        "Notice how negation words (like 'not', 'never') and filler words are stripped from the search query "
        "so the screening agent retrieves BOTH confirming and contradicting articles from all 10 trusted outlets."
    )

    if trace["web_result"] is not None:
        render_web_screening_panel(trace["web_result"])
    else:
        preview_rows = [
            {
                "Trusted Source": s["name"],
                "Category": s["category"],
                "Scoped Query": f"{trace['extracted_search_query']} site:{s['domain']}",
            }
            for s in config.TRUSTED_NEWS_SOURCES
        ]
        st.dataframe(pd.DataFrame(preview_rows), width="stretch", hide_index=True)
        st.info(
            "Check **'Also execute Live 10-Source Trusted Web Screening in Stage 5'** above and click "
            "**Run Step-by-Step Trace** to execute live RSS + BeautifulSoup screening right here."
        )


def render_about_tab() -> None:
    """Render Project Overview, Hybrid Architecture, and Limitations."""
    st.subheader("About Fake News Detector")

    st.markdown(
        """
        ### Problem Statement & Why Hybrid Verification Matters
        Text-only regression or linear ML classifiers evaluate *writing style and historical vocabulary*,
        which means they can occasionally misclassify short breaking real news as fake—or pass well-written
        fabricated claims as real. To overcome this limitation, this application combines **two independent layers**:

        1. **NLP & Machine Learning Classifier (`TF-IDF + Linear SVM`):** Trained on **63,676 deduplicated
           multi-publisher news articles** (WELFake benchmark combining Kaggle, McIntire, Reuters/ISOT, and
           BuzzFeed Political) with artifact-free preprocessing and `fit_intercept=False` to eliminate
           single-publisher and length biases.
        2. **Live 10-Source Trusted Web Screening Agent (`BeautifulSoup + RSS`):** Concurrently searches
           **10 predefined authoritative outlets** (Reuters, AP News, BBC News, The Guardian, NPR, Variety,
           The Hollywood Reporter, IGN, The Verge, and Snopes), extracts article evidence, and checks
           corroboration, debunk signals, and negation/polarity contradictions.

        ### Technologies Used
        - **Core:** Python 3, Pandas, NumPy
        - **NLP & Machine Learning:** NLTK, Scikit-learn (TF-IDF, Logistic Regression, Multinomial Naive Bayes, Linear SVM), Joblib (with SHA-256 integrity checks)
        - **Live Web Screening:** Requests, BeautifulSoup4, Concurrent ThreadPoolExecutor RSS & Excerpt Retrieval
        - **Frontend & Visualization:** Streamlit, Matplotlib, Seaborn

        ### Limitations
        - **Automated Evidence Screening Is Not Definitive Proof:** Automated stance matching can miss nuanced phrasing, paywalled full text, or breaking stories published minutes ago.
        - **Source Scope:** Screening covers 10 predefined general, entertainment, tech, and fact-checking outlets; regional or niche topics may require checking specialized local outlets.
        """
    )


def main() -> None:
    """Main Streamlit web application entry point."""
    inject_custom_css()
    model, metadata, load_error = _try_load_artifacts()
    render_header(metadata=metadata)

    tab_verify, tab_workflow, tab_sources, tab_perf, tab_about = st.tabs(
        [
            "🔍 Verify News",
            "⚙️ How It Works",
            f"🛡️ Trusted Sources ({len(config.TRUSTED_NEWS_SOURCES)})",
            "📊 Model & Evaluation",
            "ℹ️ About",
        ]
    )

    with tab_verify:
        render_verify_tab(model, metadata, load_error)
    with tab_workflow:
        render_workflow_tab(model, metadata, load_error)
    with tab_sources:
        render_trusted_sources_tab()
    with tab_perf:
        render_performance_tab(model, metadata, load_error)
    with tab_about:
        render_about_tab()


if __name__ == "__main__":
    main()
