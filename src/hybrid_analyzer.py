"""Hybrid news verification engine combining ML text classification with 10-source web screening."""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from sklearn.pipeline import Pipeline

import config
from src.predict import InvalidInputError, load_model, predict_news
from src.web_verifier import screen_all_trusted_sources

logger = logging.getLogger(__name__)


def validate_query_input(query: Optional[str], title: Optional[str] = "") -> Tuple[str, str]:
    """Validate a website-style user news query (short headline or full article)."""
    clean_body = query.strip() if isinstance(query, str) else ""
    clean_title = title.strip() if isinstance(title, str) else ""
    combined = f"{clean_title} {clean_body}".strip() if (clean_title and clean_body) else (clean_title or clean_body)

    if not combined:
        raise InvalidInputError("Please enter a news query, headline, or article to verify.")
    if len(combined) < config.MIN_QUERY_LENGTH:
        raise InvalidInputError(
            f"Query is too short ({len(combined)} characters). "
            f"Please enter at least {config.MIN_QUERY_LENGTH} characters describing the news claim."
        )
    return clean_body or clean_title, clean_title if clean_body else ""


def _synthesize_hybrid_verdict(
    ml_result: Optional[Dict[str, Any]],
    web_result: Optional[Dict[str, Any]],
) -> Dict[str, str]:
    """Combine ML linguistic classification and 10-source trusted web screening transparently."""
    ml_pred = ml_result["prediction"] if ml_result else None

    # Case 1: Web screening disabled or offline -> rely honestly on ML alone
    if web_result is None or web_result["web_verdict"] == "OFFLINE":
        if ml_pred == config.LABEL_REAL:
            return {
                "verdict": "LIKELY REAL",
                "verdict_level": "real",
                "headline_note": "ML Linguistic Pattern Matches Real Journalism (Web Screening Offline)",
                "rationale": (
                    "Live trusted-source screening was unavailable or disabled. The local ML model "
                    "classified the text style as consistent with real news reporting."
                ),
            }
        if ml_pred == config.LABEL_FAKE:
            return {
                "verdict": "LIKELY FAKE",
                "verdict_level": "fake",
                "headline_note": "ML Linguistic Pattern Matches Fake/Sensational News (Web Screening Offline)",
                "rationale": (
                    "Live trusted-source screening was unavailable or disabled. The local ML model "
                    "flagged the writing style as consistent with fake or sensationalized content."
                ),
            }
        return {
            "verdict": "UNVERIFIED",
            "verdict_level": "uncertain",
            "headline_note": "Insufficient Text for Offline ML and Web Screening Unavailable",
            "rationale": "Provide a longer news article or enable live web screening across trusted sources.",
        }

    corrob = web_result["corroborating_sources"]
    contra = web_result["contradicting_sources"]
    related = web_result["related_sources"]
    total = web_result["total_sources_screened"]

    # Case 2: Trusted sources actively contradict or debunk the claim
    if contra > 0 and contra >= corrob:
        override_note = (
            " (Rectified ML model which assessed the neutral wording as REAL.)"
            if ml_pred == config.LABEL_REAL
            else ""
        )
        return {
            "verdict": "LIKELY FAKE",
            "verdict_level": "fake",
            "headline_note": f"Contradicted / Refuted Across Trusted Sources ({contra}/{total})",
            "rationale": (
                f"{contra} of {total} predefined trusted sources contradict, deny, or debunk this claim."
                f"{override_note} Review the matched trusted articles below."
            ),
        }

    # Case 3: Multiple independent trusted sources corroborate the claim
    if corrob >= 2:
        override_note = (
            " (Rectified ML model which flagged the style/short phrasing as FAKE.)"
            if ml_pred == config.LABEL_FAKE
            else " Both the ML linguistic classifier and live trusted sources align."
        )
        return {
            "verdict": "LIKELY REAL",
            "verdict_level": "real",
            "headline_note": f"Corroborated by {corrob}/{total} Trusted News Sources",
            "rationale": (
                f"{corrob} independent trusted news outlets report aligned coverage matching this claim."
                f"{override_note}"
            ),
        }

    # Case 4: Single corroborating source (and no contradictions)
    if corrob == 1 and contra == 0:
        if ml_pred == config.LABEL_REAL or ml_pred is None:
            return {
                "verdict": "LIKELY REAL",
                "verdict_level": "real",
                "headline_note": f"Supported by 1/{total} Trusted Source & Consistent ML Pattern",
                "rationale": (
                    "One trusted news outlet reported aligned coverage and no trusted sources contradicted "
                    "the claim. Cross-check additional outlets for breaking developments."
                ),
            }
        return {
            "verdict": "NEEDS VERIFICATION",
            "verdict_level": "uncertain",
            "headline_note": "Mixed Signals: 1 Trusted Source Found, but ML Flagged Suspicious Style",
            "rationale": (
                "One trusted source carried related coverage while the ML classifier flagged unusual or "
                "sensational phrasing. Review the matched article directly before drawing conclusions."
            ),
        }

    # Case 5: Conflicting trusted sources (corroborating > contradicting > 0)
    if corrob > 0 and contra > 0:
        return {
            "verdict": "NEEDS VERIFICATION",
            "verdict_level": "uncertain",
            "headline_note": f"Conflicting Trusted Coverage ({corrob} Corroborating vs. {contra} Contradicting)",
            "rationale": (
                "Trusted outlets show mixed or evolving reporting on this claim. Inspect the linked "
                "articles below directly."
            ),
        }

    # Case 6: Zero corroborating & zero contradicting sources
    if related > 0:
        if ml_pred == config.LABEL_FAKE:
            return {
                "verdict": "LIKELY FAKE",
                "verdict_level": "fake",
                "headline_note": f"Unconfirmed Rumor ({related}/{total} Related Only) + ML Flagged FAKE",
                "rationale": (
                    f"{related} trusted sources discuss the broader topic/franchise, but none confirmed this "
                    "specific claim, and the ML classifier also flagged suspicious linguistic patterns."
                ),
            }
        return {
            "verdict": "UNVERIFIED",
            "verdict_level": "uncertain",
            "headline_note": f"Unconfirmed Across {total} Trusted Sources ({related} Related Discussions)",
            "rationale": (
                f"{related} trusted outlets mention the general subject, but none confirmed this specific "
                "claim. Even though the phrasing resembles normal news style, treat it as unverified until "
                "confirmed by reputable outlets."
            ),
        }

    # Case 7: Completely absent from all 10 trusted sources
    if ml_pred == config.LABEL_FAKE:
        return {
            "verdict": "LIKELY FAKE",
            "verdict_level": "fake",
            "headline_note": f"No Coverage in {total} Trusted Sources & ML Flagged FAKE",
            "rationale": (
                f"None of the {total} predefined trusted news sources reported this claim, and the ML "
                "classifier detected linguistic patterns associated with fake or clickbait news."
            ),
        }

    return {
        "verdict": "UNVERIFIED",
        "verdict_level": "uncertain",
        "headline_note": f"No Corroborating Coverage Found in {total} Trusted Sources",
        "rationale": (
            f"Although the ML classifier found the writing style neutral/news-like, none of the {total} "
            "predefined trusted sources reported this claim. Absence of trusted reporting is a strong "
            "caution signal for viral rumors or fabricated claims written in formal prose."
        ),
    }


def analyze_news_hybrid(
    query: str,
    title: str = "",
    model: Optional[Pipeline] = None,
    metadata: Optional[Dict[str, Any]] = None,
    enable_web_verification: bool = True,
    sources: Optional[Sequence[Dict[str, str]]] = None,
    scrape_excerpts: bool = True,
    web_fetcher: Optional[Callable[[Dict[str, str], str], Tuple[bool, list]]] = None,
) -> Dict[str, Any]:
    """Run hybrid verification: ML linguistic classification + 10-source trusted web screening."""
    body_text, clean_title = validate_query_input(query, title=title)

    # Layer 1: Local ML Linguistic Model (graceful skip if query is too short for TF-IDF)
    ml_result: Optional[Dict[str, Any]] = None
    ml_note: Optional[str] = None
    try:
        pipeline = model if model is not None else load_model()
        ml_result = predict_news(
            text=body_text,
            title=clean_title,
            model=pipeline,
            metadata=metadata,
        )
    except InvalidInputError as exc:
        ml_note = str(exc)

    # Layer 2: Live 10-Source Trusted Web Screening Agent
    web_result: Optional[Dict[str, Any]] = None
    if enable_web_verification:
        web_result = screen_all_trusted_sources(
            query=body_text,
            title=clean_title,
            sources=sources,
            scrape_excerpts=scrape_excerpts,
            fetcher=web_fetcher,
        )

    hybrid_verdict = _synthesize_hybrid_verdict(ml_result, web_result)

    return {
        "verdict": hybrid_verdict["verdict"],
        "verdict_level": hybrid_verdict["verdict_level"],
        "headline_note": hybrid_verdict["headline_note"],
        "rationale": hybrid_verdict["rationale"],
        "ml_result": ml_result,
        "ml_note": ml_note,
        "web_result": web_result,
        "disclaimer": (
            "Important: This system combines statistical NLP classification with automated screening "
            "of 10 predefined trusted news sources. Always click through to the original source articles "
            "to verify fast-moving or nuanced stories independently."
        ),
    }
