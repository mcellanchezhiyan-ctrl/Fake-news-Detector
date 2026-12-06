"""Tests for the NLP preprocessing module."""

import pytest

from src.preprocessing import TextPreprocessor, clean_text


def test_clean_text_normalizes_html_urls_and_case():
    raw = "<p>Breaking News! Visit https://example.com/news or www.test.org for MORE info!!!</p>"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "<p>" not in cleaned
    assert "breaking" in cleaned
    assert cleaned == cleaned.lower()


def test_clean_text_handles_empty_and_none_inputs():
    assert clean_text("") == ""
    assert clean_text("   \n\t  ") == ""
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_clean_text_handles_unicode_and_unusual_characters():
    raw = "Café naïve résumé — 🚀🔥 12345 @#$%"
    cleaned = clean_text(raw)
    assert "cafe" in cleaned
    assert "naive" in cleaned
    assert "resume" in cleaned
    assert "12345" not in cleaned


def test_clean_text_handles_very_short_and_large_articles():
    assert clean_text("Hi") == "hi"
    large = " ".join(["government policy report"] * 5000)
    cleaned = clean_text(large)
    assert len(cleaned.split()) > 1000


def test_text_preprocessor_transformer_consistency():
    samples = [
        "The cats are running quickly to the station.",
        "<b>Shocking</b> claim at http://fake.example.com!",
    ]
    tp = TextPreprocessor()
    out1 = tp.fit_transform(samples)
    out2 = tp.transform(samples)
    assert out1 == out2
    assert len(out1) == 2

