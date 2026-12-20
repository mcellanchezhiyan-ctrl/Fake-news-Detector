"""Reusable dark-themed UI components for the Fake News Detector web application."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

import config


def inject_custom_css() -> None:
    """Inject modern website-grade dark-theme CSS styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            max-width: 1180px;
        }
        .main-header {
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #131924 0%, #1B263B 60%, #161B22 100%);
            border: 1px solid #30363D;
            margin-bottom: 1.25rem;
        }
        .main-title {
            font-size: 2.15rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #F0F6FC;
            margin: 0;
        }
        .main-subtitle {
            font-size: 1.02rem;
            color: #9EB1C9;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .status-strip {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 0.85rem;
        }
        .status-chip {
            background-color: rgba(88, 166, 255, 0.12);
            border: 1px solid rgba(88, 166, 255, 0.35);
            color: #C9D1D9;
            padding: 0.22rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 500;
        }
        .metric-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .metric-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #8B949E;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #F0F6FC;
        }
        .verdict-card-real {
            background: linear-gradient(135deg, rgba(46, 160, 67, 0.20), rgba(22, 27, 34, 0.96));
            border: 1.5px solid #2EA043;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin: 1rem 0 1.2rem 0;
        }
        .verdict-card-fake {
            background: linear-gradient(135deg, rgba(248, 81, 73, 0.20), rgba(22, 27, 34, 0.96));
            border: 1.5px solid #F85149;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin: 1rem 0 1.2rem 0;
        }
        .verdict-card-uncertain {
            background: linear-gradient(135deg, rgba(210, 153, 34, 0.20), rgba(22, 27, 34, 0.96));
            border: 1.5px solid #D29922;
            border-radius: 14px;
            padding: 1.4rem 1.6rem;
            margin: 1rem 0 1.2rem 0;
        }
        .badge-real {
            display: inline-block;
            background-color: #2EA043;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.05rem;
            padding: 0.3rem 0.9rem;
            border-radius: 6px;
            letter-spacing: 0.05em;
        }
        .badge-fake {
            display: inline-block;
            background-color: #F85149;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.05rem;
            padding: 0.3rem 0.9rem;
            border-radius: 6px;
            letter-spacing: 0.05em;
        }
        .badge-uncertain {
            display: inline-block;
            background-color: #D29922;
            color: #0E1117;
            font-weight: 800;
            font-size: 1.05rem;
            padding: 0.3rem 0.9rem;
            border-radius: 6px;
            letter-spacing: 0.05em;
        }
        .source-tile {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.65rem;
            min-height: 92px;
        }
        .source-tile-corroborated {
            border-color: #2EA043;
            background: linear-gradient(180deg, rgba(46, 160, 67, 0.12), #161B22);
        }
        .source-tile-contradicted {
            border-color: #F85149;
            background: linear-gradient(180deg, rgba(248, 81, 73, 0.12), #161B22);
        }
        .source-tile-related {
            border-color: #58A6FF;
            background: linear-gradient(180deg, rgba(88, 166, 255, 0.10), #161B22);
        }
        .source-name {
            font-weight: 700;
            font-size: 0.95rem;
            color: #F0F6FC;
        }
        .source-meta {
            font-size: 0.77rem;
            color: #8B949E;
            margin-top: 0.1rem;
        }
        .pill-sm {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.14rem 0.5rem;
            border-radius: 999px;
            margin-top: 0.45rem;
            letter-spacing: 0.03em;
        }
        .pill-corroborated { background: rgba(46, 160, 67, 0.22); color: #56D364; border: 1px solid #2EA043; }
        .pill-contradicted { background: rgba(248, 81, 73, 0.22); color: #FF7B72; border: 1px solid #F85149; }
        .pill-related { background: rgba(88, 166, 255, 0.20); color: #79C0FF; border: 1px solid #388BFD; }
        .pill-nomatch { background: rgba(139, 148, 158, 0.15); color: #8B949E; border: 1px solid #30363D; }
        .pill-unavailable { background: rgba(210, 153, 34, 0.18); color: #E3B341; border: 1px solid #9E6A03; }
        .evidence-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .evidence-title a {
            color: #58A6FF;
            text-decoration: none;
            font-weight: 700;
            font-size: 1.02rem;
        }
        .evidence-title a:hover {
            text-decoration: underline;
        }
        .evidence-snippet {
            color: #C9D1D9;
            font-size: 0.9rem;
            margin-top: 0.45rem;
            line-height: 1.45;
        }
        .evidence-reason {
            color: #8B949E;
            font-size: 0.82rem;
            margin-top: 0.45rem;
        }
        .term-pill {
            display: inline-block;
            background-color: #21262D;
            border: 1px solid #30363D;
            color: #C9D1D9;
            padding: 0.22rem 0.6rem;
            border-radius: 999px;
            font-size: 0.85rem;
            margin: 0.2rem 0.25rem 0.2rem 0;
        }
        .disclaimer-box {
            background-color: rgba(210, 153, 34, 0.12);
            border-left: 4px solid #D29922;
            padding: 0.9rem 1.1rem;
            border-radius: 6px;
            color: #E6EDF3;
            margin-top: 1rem;
            font-size: 0.91rem;
        }
        .flow-grid {
            display: grid;
            grid-template-columns: repeat(5, 1fr);
            gap: 0.6rem;
            margin: 0.85rem 0 1.4rem 0;
        }
        .flow-step {
            background: linear-gradient(180deg, #1B2332 0%, #161B22 100%);
            border: 1px solid #30363D;
            border-top: 3px solid #58A6FF;
            border-radius: 10px;
            padding: 0.8rem 0.85rem;
        }
        .flow-step-num {
            font-size: 0.72rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #58A6FF;
        }
        .flow-step-title {
            font-size: 0.93rem;
            font-weight: 700;
            color: #F0F6FC;
            margin-top: 0.2rem;
        }
        .flow-step-desc {
            font-size: 0.78rem;
            color: #8B949E;
            margin-top: 0.28rem;
            line-height: 1.35;
        }
        .tok-pill {
            display: inline-block;
            padding: 0.2rem 0.58rem;
            border-radius: 6px;
            font-size: 0.83rem;
            font-family: monospace;
            margin: 0.18rem 0.22rem 0.18rem 0;
        }
        .tok-kept {
            background: rgba(88, 166, 255, 0.16);
            border: 1px solid #388BFD;
            color: #A5D6FF;
        }
        .tok-stop {
            background: rgba(139, 148, 158, 0.12);
            border: 1px dashed #484F58;
            color: #8B949E;
            text-decoration: line-through;
        }
        .tok-artifact {
            background: rgba(210, 153, 34, 0.16);
            border: 1px dashed #D29922;
            color: #E3B341;
            text-decoration: line-through;
        }
        .tok-lemma {
            background: rgba(46, 160, 67, 0.16);
            border: 1px solid #2EA043;
            color: #7EE787;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(metadata: Dict[str, Any] | None = None) -> None:
    """Render the website-style application hero banner."""
    model_chip = (
        f"ML Engine: {html.escape(str(metadata['selected_model']))}"
        if metadata
        else "ML Engine: Offline"
    )
    corpus_chip = (
        f"Corpus: {metadata['dataset_stats']['total_samples']:,} Articles"
        if metadata
        else "Corpus: Not Loaded"
    )
    sources_chip = f"Live Web Screening: {len(config.TRUSTED_NEWS_SOURCES)} Trusted Sources"

    st.markdown(
        f"""
        <div class="main-header">
            <h1 class="main-title">FAKE NEWS DETECTOR</h1>
            <p class="main-subtitle">
                AI-powered News Verification &amp; Analysis combining NLP Machine Learning with Live 10-Source Trusted Web Screening.
            </p>
            <div class="status-strip">
                <span class="status-chip">🧠 {model_chip}</span>
                <span class="status-chip">📚 {corpus_chip}</span>
                <span class="status-chip">🌐 {sources_chip}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str) -> None:
    """Render a styled dark-theme KPI card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_ml_panel(ml_result: Dict[str, Any] | None, ml_note: str | None = None) -> None:
    """Render the local ML linguistic analysis breakdown."""
    st.markdown("### 🧠 Layer 1: ML Linguistic Classification")
    if ml_result is None:
        st.info(ml_note or "ML linguistic analysis was skipped because the input was too short.")
        return

    pred = ml_result["prediction"]
    badge_cls = "badge-real" if pred == config.LABEL_REAL else "badge-fake"
    safe_model = html.escape(str(ml_result["selected_model"]))
    safe_explanation = html.escape(str(ml_result["explanation"]))

    st.markdown(
        f"""
        <div class="metric-card">
            <span class="{badge_cls}">ML: {pred}</span>
            <span style="margin-left: 0.7rem; color: #C9D1D9; font-size: 0.93rem;">
                <strong>Model:</strong> {safe_model} &nbsp;|&nbsp;
                <strong>Analyzed Tokens:</strong> {ml_result["cleaned_word_count"]}
            </span>
            <p style="margin-top: 0.7rem; margin-bottom: 0; color: #E6EDF3; font-size: 0.92rem;">
                {safe_explanation}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    conf = ml_result["confidence"]
    if conf["type"] == "probability":
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("Predicted Probability", f"{conf['predicted_probability'] * 100:.2f}%")
        with c2:
            render_metric_card("REAL Probability", f"{conf['prob_real'] * 100:.2f}%")
        with c3:
            render_metric_card("FAKE Probability", f"{conf['prob_fake'] * 100:.2f}%")
    elif conf["type"] == "decision_score":
        c1, c2 = st.columns([1, 2.2])
        with c1:
            render_metric_card("SVM Decision Margin", f"{conf['decision_score']:+.4f}")
        with c2:
            st.info(
                "Linear SVM outputs an uncalibrated hyperplane margin (not a probability). "
                "Positive scores favor REAL journalism style; negative scores favor FAKE/clickbait style."
            )

    top_terms: List[Any] = ml_result.get("top_contributing_terms", [])
    if top_terms:
        st.markdown("**Top Contributing Linguistic Terms**")
        pills_html = "".join(
            f'<span class="term-pill">{html.escape(str(term))} ({score:.3f})</span>'
            for term, score in top_terms
        )
        st.markdown(pills_html, unsafe_allow_html=True)


def render_web_screening_panel(web_result: Dict[str, Any] | None) -> None:
    """Render the 10-source trusted web screening grid and matched evidence articles."""
    st.markdown("### 🌐 Layer 2: Live Trusted-Source Web Screening (10 Sources)")
    if web_result is None:
        st.info("Live web screening is currently disabled. Enable it above to cross-check 10 trusted outlets.")
        return

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_metric_card("Sources Reached", f"{web_result['sources_reachable']} / {web_result['total_sources_screened']}")
    with m2:
        render_metric_card("Corroborating", str(web_result["corroborating_sources"]))
    with m3:
        render_metric_card("Contradicting", str(web_result["contradicting_sources"]))
    with m4:
        render_metric_card("Related / Topic", str(web_result["related_sources"]))

    st.caption(
        f"**Extracted Search Query:** `{web_result['search_query_used']}` — {web_result['web_summary']}"
    )

    # 2 x 5 grid showing status across all 10 predefined trusted sources
    sources = web_result["source_results"]
    status_meta = {
        "CORROBORATED": ("source-tile-corroborated", "pill-corroborated", "✓ CORROBORATED"),
        "CONTRADICTED": ("source-tile-contradicted", "pill-contradicted", "✕ CONTRADICTED"),
        "RELATED": ("source-tile-related", "pill-related", "• RELATED"),
        "NO_MATCH": ("", "pill-nomatch", "— NO MATCH"),
        "UNAVAILABLE": ("", "pill-unavailable", "! UNAVAILABLE"),
    }

    for row_start in range(0, len(sources), 5):
        row_sources = sources[row_start : row_start + 5]
        cols = st.columns(len(row_sources))
        for col, src in zip(cols, row_sources):
            tile_cls, pill_cls, pill_label = status_meta.get(
                src["status"], ("", "pill-nomatch", src["status"])
            )
            count_note = f" ({src['match_count']})" if src["match_count"] > 0 else ""
            with col:
                st.markdown(
                    f"""
                    <div class="source-tile {tile_cls}">
                        <div class="source-name">{html.escape(src['name'])}</div>
                        <div class="source-meta">{html.escape(src['domain'])}</div>
                        <div class="source-meta">{html.escape(src['category'])}</div>
                        <span class="pill-sm {pill_cls}">{pill_label}{count_note}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    matched = web_result.get("matched_articles", [])
    if matched:
        st.markdown("#### 📰 Matched Coverage from Trusted Outlets")
        stance_badge = {
            "CORROBORATES": ("pill-corroborated", "CORROBORATES"),
            "CONTRADICTS": ("pill-contradicted", "CONTRADICTS"),
            "RELATED": ("pill-related", "RELATED"),
        }
        for art in matched[:8]:
            s_cls, s_label = stance_badge.get(art["stance"], ("pill-related", art["stance"]))
            safe_title = html.escape(art["title"])
            safe_url = html.escape(art["url"], quote=True)
            safe_source = html.escape(art["source_name"])
            safe_date = html.escape(art.get("published") or "Recent")
            excerpt = art.get("scraped_excerpt") or art.get("snippet") or ""
            safe_excerpt = html.escape(excerpt[:360] + ("..." if len(excerpt) > 360 else ""))
            safe_reason = html.escape(art.get("stance_reason", ""))
            rel_pct = int(round(art.get("relevance_score", 0.0) * 100))

            st.markdown(
                f"""
                <div class="evidence-card">
                    <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.4rem;">
                        <div>
                            <span class="pill-sm {s_cls}" style="margin-top:0;">{s_label}</span>
                            <span style="margin-left:0.5rem; font-weight:700; color:#F0F6FC;">{safe_source}</span>
                            <span style="margin-left:0.45rem; color:#8B949E; font-size:0.82rem;">• {safe_date}</span>
                        </div>
                        <span style="color:#8B949E; font-size:0.82rem;">Relevance: {rel_pct}%</span>
                    </div>
                    <div class="evidence-title" style="margin-top:0.5rem;">
                        <a href="{safe_url}" target="_blank" rel="noopener noreferrer">{safe_title} ↗</a>
                    </div>
                    <div class="evidence-snippet">{safe_excerpt}</div>
                    <div class="evidence-reason"><strong>Assessment note:</strong> {safe_reason}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info(
            "No matching articles were found across the 10 predefined trusted sources for this query."
        )


def render_hybrid_result(result: Dict[str, Any]) -> None:
    """Render the complete unified hybrid verdict + web screening + ML analysis."""
    level = result["verdict_level"]
    card_cls = {
        "real": "verdict-card-real",
        "fake": "verdict-card-fake",
        "uncertain": "verdict-card-uncertain",
    }.get(level, "verdict-card-uncertain")
    badge_cls = {
        "real": "badge-real",
        "fake": "badge-fake",
        "uncertain": "badge-uncertain",
    }.get(level, "badge-uncertain")

    safe_verdict = html.escape(str(result["verdict"]))
    safe_note = html.escape(str(result["headline_note"]))
    safe_rationale = html.escape(str(result["rationale"]))
    safe_disclaimer = html.escape(str(result["disclaimer"]))

    st.markdown(
        f"""
        <div class="{card_cls}">
            <span class="{badge_cls}">{safe_verdict}</span>
            <span style="margin-left: 0.75rem; font-size: 1.08rem; font-weight: 700; color: #F0F6FC;">
                {safe_note}
            </span>
            <p style="margin-top: 0.85rem; margin-bottom: 0; color: #E6EDF3; font-size: 0.96rem; line-height: 1.5;">
                {safe_rationale}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_web_screening_panel(result.get("web_result"))
    st.divider()
    render_ml_panel(result.get("ml_result"), ml_note=result.get("ml_note"))

    st.markdown(
        f'<div class="disclaimer-box">⚠️ {safe_disclaimer}</div>',
        unsafe_allow_html=True,
    )


def render_image_if_exists(path: Path, caption: str) -> None:
    """Display an evaluation image if present on disk."""
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.warning(f"Visualization not found at `{path}`. Run `python -m src.train` to generate it.")


def render_workflow_diagram() -> None:
    """Render the 5-stage visual architecture flow banner."""
    st.markdown(
        """
        <div class="flow-grid">
            <div class="flow-step">
                <div class="flow-step-num">Stage 1</div>
                <div class="flow-step-title">Normalize &amp; Clean</div>
                <div class="flow-step-desc">Strip HTML, URLs, wire datelines like (Reuters), and curly quotes.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Stage 2</div>
                <div class="flow-step-title">Tokenize &amp; Lemmatize</div>
                <div class="flow-step-desc">Split words, filter stopwords &amp; artifacts, reduce to WordNet lemmas.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Stage 3</div>
                <div class="flow-step-title">TF-IDF Vectors</div>
                <div class="flow-step-desc">Convert unigrams &amp; bigrams into an L2-normalized 25,000-D vector.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Stage 4</div>
                <div class="flow-step-title">ML Classification</div>
                <div class="flow-step-desc">Compute Linear SVM hyperplane dot product w · x to assess style.</div>
            </div>
            <div class="flow-step">
                <div class="flow-step-num">Stage 5</div>
                <div class="flow-step-title">10-Source Web Check</div>
                <div class="flow-step-desc">Screen 10 trusted outlets live, check stance, and fuse hybrid verdict.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_token_stream(
    raw_tokens: List[str],
    removed_tokens: List[Dict[str, str]],
) -> None:
    """Render color-coded token pills showing kept vs. removed stopwords/artifacts."""
    reason_map: Dict[str, str] = {}
    for item in removed_tokens:
        reason_map[item["token"]] = item["reason"]

    pills: List[str] = []
    for tok in raw_tokens:
        safe_tok = html.escape(tok)
        reason = reason_map.get(tok)
        if reason == "publisher_artifact":
            pills.append(f'<span class="tok-pill tok-artifact" title="Removed publisher/scraper artifact">{safe_tok}</span>')
        elif reason in ("stopword", "single_char"):
            pills.append(f'<span class="tok-pill tok-stop" title="Removed {reason}">{safe_tok}</span>')
        else:
            pills.append(f'<span class="tok-pill tok-kept" title="Kept content token">{safe_tok}</span>')

    st.markdown("".join(pills), unsafe_allow_html=True)
    st.caption(
        "Legend: Blue = kept content word | Gray strikethrough = English stopword | "
        "Amber strikethrough = stripped publisher/scraper artifact (e.g. reuters, via, twitter)."
    )
