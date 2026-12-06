"""Reusable dark-themed UI components for the Fake News Detector Streamlit app."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

import config


def inject_custom_css() -> None:
    """Inject modern dark-theme CSS styling for cards, badges, and typography."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #161B22 0%, #1C2333 100%);
            border: 1px solid #30363D;
            margin-bottom: 1.5rem;
        }
        .main-title {
            font-size: 2.1rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            color: #F0F6FC;
            margin: 0;
        }
        .main-subtitle {
            font-size: 1.02rem;
            color: #8B949E;
            margin-top: 0.35rem;
            margin-bottom: 0;
        }
        .metric-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .metric-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #8B949E;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F0F6FC;
        }
        .prediction-card-real {
            background: linear-gradient(135deg, rgba(46, 160, 67, 0.16), rgba(22, 27, 34, 0.95));
            border: 1.5px solid #2EA043;
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-top: 1rem;
        }
        .prediction-card-fake {
            background: linear-gradient(135deg, rgba(248, 81, 73, 0.16), rgba(22, 27, 34, 0.95));
            border: 1.5px solid #F85149;
            border-radius: 12px;
            padding: 1.35rem 1.5rem;
            margin-top: 1rem;
        }
        .pred-badge-real {
            display: inline-block;
            background-color: #2EA043;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.15rem;
            padding: 0.3rem 0.9rem;
            border-radius: 6px;
            letter-spacing: 0.06em;
        }
        .pred-badge-fake {
            display: inline-block;
            background-color: #F85149;
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.15rem;
            padding: 0.3rem 0.9rem;
            border-radius: 6px;
            letter-spacing: 0.06em;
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
            font-size: 0.93rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Render the application banner."""
    st.markdown(
        """
        <div class="main-header">
            <h1 class="main-title">FAKE NEWS DETECTOR</h1>
            <p class="main-subtitle">
                AI-powered News Analysis using Natural Language Processing and Machine Learning.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str) -> None:
    """Render a styled dark-theme KPI card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result(result: Dict[str, Any]) -> None:
    """Render the prediction card, confidence/score details, terms, and disclaimer."""
    pred = result["prediction"]
    is_real = pred == config.LABEL_REAL
    card_cls = "prediction-card-real" if is_real else "prediction-card-fake"
    badge_cls = "pred-badge-real" if is_real else "pred-badge-fake"
    status_phrase = "Likely Authentic / Real News Pattern" if is_real else "Likely Fake / Disinformation Pattern"

    safe_model = html.escape(str(result["selected_model"]))
    safe_explanation = html.escape(str(result["explanation"]))
    safe_disclaimer = html.escape(str(result["disclaimer"]))

    st.markdown(
        f"""
        <div class="{card_cls}">
            <span class="{badge_cls}">{pred}</span>
            <span style="margin-left: 0.75rem; font-size: 1.05rem; font-weight: 600; color: #F0F6FC;">
                {status_phrase}
            </span>
            <p style="margin-top: 0.85rem; margin-bottom: 0.25rem; color: #C9D1D9;">
                <strong>Selected Model:</strong> {safe_model} &nbsp;|&nbsp;
                <strong>Analyzed Tokens:</strong> {result["cleaned_word_count"]}
            </p>
            <p style="margin-top: 0.45rem; color: #E6EDF3;">
                {safe_explanation}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    conf = result["confidence"]
    st.markdown("#### Model Confidence / Decision Output")
    if conf["type"] == "probability":
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("Predicted Class Probability", f"{conf['predicted_probability'] * 100:.2f}%")
        with c2:
            render_metric_card("REAL Probability", f"{conf['prob_real'] * 100:.2f}%")
        with c3:
            render_metric_card("FAKE Probability", f"{conf['prob_fake'] * 100:.2f}%")
    elif conf["type"] == "decision_score":
        c1, c2 = st.columns(2)
        with c1:
            render_metric_card("SVM Decision Score", f"{conf['decision_score']:+.4f}")
        with c2:
            st.info(
                "Note: Linear SVM outputs an uncalibrated hyperplane margin (decision score), "
                "not a probability percentage. Positive scores favor REAL; negative scores favor FAKE."
            )
    else:
        st.info("The selected classifier does not expose probability or decision-score outputs.")

    top_terms: List[Any] = result.get("top_contributing_terms", [])
    if top_terms:
        st.markdown("#### Top Influential Terms in Article")
        pills_html = "".join(
            f'<span class="term-pill">{html.escape(str(term))} ({score:.3f})</span>'
            for term, score in top_terms
        )
        st.markdown(pills_html, unsafe_allow_html=True)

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

