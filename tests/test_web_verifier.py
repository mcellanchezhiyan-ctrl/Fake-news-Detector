"""Unit and integration tests for the 10-source web screening agent and hybrid analyzer."""

import pytest

import config
from src.hybrid_analyzer import _synthesize_hybrid_verdict, analyze_news_hybrid, validate_query_input
from src.predict import InvalidInputError
from src.web_verifier import (
    analyze_article_stance,
    compute_relevance_score,
    extract_direct_url,
    extract_search_query,
    screen_all_trusted_sources,
)


def test_ten_predefined_trusted_sources_configured():
    assert len(config.TRUSTED_NEWS_SOURCES) == 10
    domains = [s["domain"] for s in config.TRUSTED_NEWS_SOURCES]
    assert len(set(domains)) == 10
    assert "reuters.com" in domains
    assert "variety.com" in domains
    assert "snopes.com" in domains


def test_extract_search_query_strips_negation_for_balanced_retrieval():
    q = extract_search_query("Thor will not return in Avengers: Secret Wars")
    low = q.lower()
    assert "thor" in low
    assert "secret" in low
    assert "wars" in low
    assert "not" not in low.split()


def test_extract_direct_url_unwraps_bing_redirect_and_blocks_bad_schemes():
    bing = (
        "http://www.bing.com/news/apiclick.aspx?ref=FexRss&url="
        "https%3a%2f%2fvariety.com%2f2026%2ffilm%2fnews%2fthor-secret-wars-123%2f"
    )
    assert extract_direct_url(bing) == "https://variety.com/2026/film/news/thor-secret-wars-123/"
    assert extract_direct_url("javascript:alert(1)") == ""


def test_compute_relevance_score_filters_unrelated_articles():
    claim = "Thor will not return in Avengers Secret Wars"
    rel_good, matched_good = compute_relevance_score(
        claim, "Chris Hemsworth Thor confirmed to return in Avengers: Secret Wars"
    )
    rel_bad, _ = compute_relevance_score(
        claim, "Federal Reserve holds interest rates steady in December meeting"
    )
    assert rel_good >= 0.65
    assert "thor" in matched_good
    assert rel_bad < 0.2


def test_stance_detection_contradiction_corroboration_debunk_and_roundup():
    # Negated claim contradicted by affirmative confirmation
    stance1, _ = analyze_article_stance(
        "Thor will not return in Avengers: Secret Wars",
        "Chris Hemsworth Confirmed to Return as Thor in Avengers: Secret Wars",
        "Marvel Studios officially confirmed Thor will return in Secret Wars.",
        source_id="variety",
    )
    assert stance1 == "CONTRADICTS"

    # Generic spoiler roundup should stay RELATED rather than overclaiming
    stance2, _ = analyze_article_stance(
        "Thor will not return in Avengers: Secret Wars",
        "Avengers: Doomsday Cast: All the Deaths and Who Survives for Secret Wars",
        "Here is our guide to every major cameo and spoiler.",
        source_id="variety",
    )
    assert stance2 == "RELATED"

    # Explicit debunk by Snopes
    stance3, _ = analyze_article_stance(
        "Miracle lemon juice trick cures all cancers overnight",
        "Fact Check: False claim that lemon juice cures cancer overnight",
        "There is no evidence supporting this viral hoax.",
        source_id="snopes",
    )
    assert stance3 == "CONTRADICTS"

    # Aligned real news corroboration
    stance4, _ = analyze_article_stance(
        "Bank of England keeps interest rates on hold in December decision",
        "Bank of England opts to keep interest rates on hold in December",
        "Policymakers voted to keep benchmark interest rates unchanged.",
        source_id="apnews",
    )
    assert stance4 == "CORROBORATES"


def test_screen_all_trusted_sources_with_mock_fetcher():
    def mock_fetcher(source, search_query):
        if source["id"] in ("variety", "thr"):
            return True, [
                {
                    "title": "Chris Hemsworth Confirmed to Return as Thor in Avengers: Secret Wars",
                    "snippet": "Marvel confirmed Thor will return in Avengers: Secret Wars.",
                    "url": f"https://{source['domain']}/film/thor-returns",
                    "published": "Fri, 18 Dec 2026 12:00:00 GMT",
                    "via": "mock",
                }
            ]
        return True, []

    res = screen_all_trusted_sources(
        query="Thor will not return in Avengers: Secret Wars",
        scrape_excerpts=False,
        fetcher=mock_fetcher,
    )
    assert res["total_sources_screened"] == 10
    assert res["sources_reachable"] == 10
    assert res["contradicting_sources"] == 2
    assert res["web_verdict"] == "CONTRADICTED"


def test_hybrid_fusion_rectifies_ml_false_negative_and_false_positive():
    # ML wrongly says FAKE, but 3 trusted sources corroborate -> LIKELY REAL
    v1 = _synthesize_hybrid_verdict(
        ml_result={"prediction": "FAKE"},
        web_result={
            "web_verdict": "CORROBORATED",
            "total_sources_screened": 10,
            "corroborating_sources": 3,
            "contradicting_sources": 0,
            "related_sources": 1,
        },
    )
    assert v1["verdict"] == "LIKELY REAL"
    assert "rectified" in v1["rationale"].lower()

    # ML wrongly says REAL, but trusted sources contradict/debunk -> LIKELY FAKE
    v2 = _synthesize_hybrid_verdict(
        ml_result={"prediction": "REAL"},
        web_result={
            "web_verdict": "CONTRADICTED",
            "total_sources_screened": 10,
            "corroborating_sources": 0,
            "contradicting_sources": 2,
            "related_sources": 0,
        },
    )
    assert v2["verdict"] == "LIKELY FAKE"

    # ML says REAL, but 0 of 10 trusted sources have coverage -> UNVERIFIED
    v3 = _synthesize_hybrid_verdict(
        ml_result={"prediction": "REAL"},
        web_result={
            "web_verdict": "NO_COVERAGE",
            "total_sources_screened": 10,
            "corroborating_sources": 0,
            "contradicting_sources": 0,
            "related_sources": 0,
        },
    )
    assert v3["verdict"] == "UNVERIFIED"


def test_validate_query_input_rejects_too_short():
    with pytest.raises(InvalidInputError):
        validate_query_input("")
    with pytest.raises(InvalidInputError):
        validate_query_input("short")


def test_analyze_news_hybrid_end_to_end_with_mock_web():
    if not config.MODEL_PATH.exists():
        pytest.skip("Trained production model not found.")

    def mock_fetcher(source, search_query):
        if source["id"] in ("reuters", "apnews", "bbc"):
            return True, [
                {
                    "title": "Bank of England keeps interest rates on hold in December decision",
                    "snippet": "The Bank of England held interest rates steady on Thursday.",
                    "url": f"https://{source['domain']}/business/boe-rates",
                    "published": "Thu, 17 Dec 2026 12:00:00 GMT",
                    "via": "mock",
                }
            ]
        return True, []

    res = analyze_news_hybrid(
        query="Bank of England keeps interest rates on hold in December decision",
        enable_web_verification=True,
        scrape_excerpts=False,
        web_fetcher=mock_fetcher,
    )
    assert res["verdict"] == "LIKELY REAL"
    assert res["web_result"]["corroborating_sources"] == 3
    assert res["ml_result"] is not None
