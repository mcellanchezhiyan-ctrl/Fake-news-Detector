"""Trusted-source web screening & scraping agent for live news cross-verification.

Screens 10 predefined, high-authority news & fact-checking sources concurrently
via structured RSS search (Bing News RSS + batched Google News RSS) and optional
BeautifulSoup excerpt extraction from verified trusted-domain article pages.
"""

from __future__ import annotations

import concurrent.futures
import html
import logging
import re
import urllib.parse
import xml.etree.ElementTree as ET
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from bs4 import BeautifulSoup
import requests

import config
from src.preprocessing import _get_stopwords

logger = logging.getLogger(__name__)

_HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

_NEGATION_WORDS = frozenset(
    {
        "not",
        "never",
        "no",
        "none",
        "nor",
        "neither",
        "without",
        "wont",
        "won't",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "didnt",
        "didn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "wasnt",
        "wasn't",
        "cant",
        "can't",
        "cannot",
        "refuse",
        "refuses",
        "refused",
        "cancel",
        "cancels",
        "canceled",
        "cancelled",
        "quit",
        "quits",
        "dropped",
        "exit",
        "exits",
        "exited",
        "leaves",
        "leaving",
        "dead",
        "dies",
        "died",
        "killed",
        "ban",
        "bans",
        "banned",
    }
)

_SEARCH_SKIP_WORDS = _NEGATION_WORDS | frozenset(
    {
        "breaking",
        "news",
        "report",
        "reports",
        "reported",
        "rumor",
        "rumors",
        "rumour",
        "claim",
        "claims",
        "true",
        "false",
        "fake",
        "real",
        "hoax",
        "shocking",
        "confirmed",
        "official",
        "will",
        "would",
        "could",
        "should",
        "says",
        "said",
        "according",
        "article",
        "movie",
        "film",
    }
)

_DEBUNK_PHRASES = (
    "debunked",
    "debunks",
    "false claim",
    "fake news",
    "is false",
    "rated false",
    "hoax",
    "no evidence",
    "not true",
    "unfounded",
    "fabricated",
    "misleading claim",
    "denies rumor",
    "denies rumors",
    "denied rumors",
    "denies claim",
    "shuts down rumor",
    "shut down rumor",
    "fact check: false",
    "fact-check: false",
    "pants on fire",
    "satire",
)

_CONFIRM_PHRASES = (
    "confirmed",
    "confirms",
    "will return",
    "set to return",
    "is returning",
    "returns",
    "returning",
    "survives",
    "survived",
    "officially",
    "announced",
    "announces",
    "approved",
    "agrees",
    "agreed",
    "reached an agreement",
    "defeated",
    "won",
    "wins",
    "kept interest rates",
    "published new",
)

_RUMOR_UNCERTAIN_PHRASES = (
    "rumor",
    "rumors",
    "rumour",
    "speculation",
    "unconfirmed",
    "might",
    "could ",
    "may ",
    "who survives",
    "ending explained",
    "what that credits scene means",
    "discuss with spoilers",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _strip_html(raw: str) -> str:
    """Remove HTML tags and unescape entities from RSS snippets."""
    if not raw:
        return ""
    cleaned = _TAG_STRIP_RE.sub(" ", html.unescape(raw))
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_direct_url(link: str) -> str:
    """Unwrap Bing News redirect links to recover the canonical trusted article URL."""
    if not link:
        return ""
    try:
        parsed = urllib.parse.urlparse(link.strip())
        if parsed.scheme not in ("http", "https"):
            return ""
        if "bing.com" in parsed.netloc.lower() and parsed.path.lower().endswith("apiclick.aspx"):
            qs = urllib.parse.parse_qs(parsed.query)
            if "url" in qs and qs["url"]:
                target = qs["url"][0].strip()
                t_parsed = urllib.parse.urlparse(target)
                if t_parsed.scheme in ("http", "https"):
                    return target
        return link.strip()
    except Exception:
        return ""


def _is_trusted_url(url: str, trusted_domains: Sequence[str]) -> bool:
    """Validate that a URL is HTTP(S) and belongs to one of the configured trusted domains."""
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.netloc.lower().split(":")[0]
        return any(host == d or host.endswith(f".{d}") for d in trusted_domains)
    except Exception:
        return False


def extract_search_query(query: str, title: str = "", max_terms: int = 8) -> str:
    """Distill a user headline or full article into a high-signal search query.

    Strips negation and filler words so search retrieves both corroborating and
    refuting articles from trusted sources.
    """
    base_text = title.strip() if title and len(title.strip()) >= 12 else query.strip()
    # If full article text without title, focus on the lead sentence(s)
    if len(base_text) > 220:
        sentences = _SENTENCE_SPLIT_RE.split(base_text)
        base_text = " ".join(sentences[:2])[:260]

    sw = _get_stopwords()
    raw_tokens = _TOKEN_RE.findall(base_text)

    scored: List[Tuple[int, int, str]] = []
    seen_lower: set[str] = set()
    for idx, tok in enumerate(raw_tokens):
        low = tok.lower().strip("'")
        if len(low) <= 1 or low in sw or low in _SEARCH_SKIP_WORDS or low in seen_lower:
            continue
        seen_lower.add(low)
        # Prioritize capitalized proper nouns/entities and numbers
        is_entity = 1 if (tok[0].isupper() and idx > 0) or tok.isupper() or tok.isdigit() else 0
        scored.append((is_entity, -idx, tok.strip("'")))

    # Keep entity tokens first, preserving original reading order among selected tokens
    selected = sorted(scored, reverse=True)[:max_terms]
    selected_in_order = sorted(selected, key=lambda item: -item[1])
    terms = [item[2] for item in selected_in_order]

    if not terms:
        fallback = [t.strip("'") for t in raw_tokens if len(t) > 1][:max_terms]
        return " ".join(fallback)
    return " ".join(terms)


def _extract_claim_tokens(text: str) -> Tuple[set[str], set[str]]:
    """Return (informative_tokens_lower, entity_tokens_lower) from a claim."""
    sw = _get_stopwords()
    raw = _TOKEN_RE.findall(text)
    informative: set[str] = set()
    entities: set[str] = set()
    for idx, tok in enumerate(raw):
        low = tok.lower().strip("'")
        if len(low) <= 1 or low in sw or low in _SEARCH_SKIP_WORDS:
            continue
        informative.add(low)
        if (tok[0].isupper() and idx > 0) or tok.isupper() or tok.isdigit():
            entities.add(low)
    return informative, entities


def compute_relevance_score(claim_text: str, article_text: str) -> Tuple[float, List[str]]:
    """Compute weighted lexical relevance [0.0, 1.0] between claim and trusted article."""
    informative, entities = _extract_claim_tokens(claim_text)
    if not informative:
        return 0.0, []

    art_tokens = {t.lower().strip("'") for t in _TOKEN_RE.findall(article_text) if len(t) > 1}
    if not art_tokens:
        return 0.0, []

    total_weight = 0.0
    matched_weight = 0.0
    matched_terms: List[str] = []

    for tok in sorted(informative):
        w = 1.6 if tok in entities else 1.0
        total_weight += w
        # Direct or simple plural/stem prefix match (e.g., war/wars, rate/rates)
        if tok in art_tokens or (len(tok) >= 4 and any(at.startswith(tok[: max(4, len(tok) - 1)]) for at in art_tokens)):
            matched_weight += w
            matched_terms.append(tok)

    score = matched_weight / total_weight if total_weight > 0 else 0.0
    return round(min(1.0, score), 4), matched_terms


def _has_negation(text: str) -> bool:
    """Detect whether text contains explicit negation/exit/cancellation cues."""
    tokens = {t.lower() for t in _TOKEN_RE.findall(text)}
    if tokens & _NEGATION_WORDS:
        return True
    lower = text.lower()
    return any(p in lower for p in ("no longer", "won't", "will not", "did not", "does not", "is not", "not returning"))


def analyze_article_stance(
    claim_text: str,
    article_title: str,
    article_body: str,
    source_id: str = "",
) -> Tuple[str, str]:
    """Determine whether a relevant trusted article CORROBORATES, CONTRADICTS, or is RELATED.

    Inspects debunk/fact-check signals, rumor framing, and negation/polarity alignment
    around the matched subject terms.
    """
    combined_article = f"{article_title}. {article_body}".strip()
    art_lower = combined_article.lower()
    title_lower = article_title.lower()

    # 1. Explicit debunk / hoax / fact-check refutation signals
    for phrase in _DEBUNK_PHRASES:
        if phrase in art_lower:
            return "CONTRADICTS", f"Trusted source flags or refutes claim ('{phrase}')."

    # Snopes fact-checks with 'False' / 'Unfounded' / 'Fake' in title/snippet
    if source_id == "snopes":
        if any(w in art_lower for w in ("false", "fake", "hoax", "unfounded", "rumor", "misleading")):
            return "CONTRADICTS", "Fact-checking outlet (Snopes) addresses this as a debunked or unverified rumor."

    # 2. Check relevant sentences (headline + sentences mentioning claim keywords)
    claim_tokens, _ = _extract_claim_tokens(claim_text)
    sentences = _SENTENCE_SPLIT_RE.split(combined_article)
    focus_sentences = [
        s for s in sentences
        if any(tok in s.lower() for tok in claim_tokens)
    ]
    focus_text = " ".join(focus_sentences[:3]) if focus_sentences else combined_article
    focus_lower = focus_text.lower()

    claim_negated = _has_negation(claim_text)
    article_negated = _has_negation(focus_text)
    has_confirm_cue = any(p in focus_lower for p in _CONFIRM_PHRASES)
    has_rumor_cue = title_lower.endswith("?") or any(p in title_lower for p in _RUMOR_UNCERTAIN_PHRASES)

    # Check whether the headline is a generic recap / review / spoiler roundup
    is_generic_roundup = any(
        p in title_lower
        for p in (
            "ending explained",
            "who survives",
            "all the deaths",
            "movie review",
            "discuss with spoilers",
            "cameos",
            "guide",
        )
    )

    # 3. Polarity conflict analysis
    if claim_negated:
        if is_generic_roundup:
            return (
                "RELATED",
                "Trusted source covers the broader release/cast roundup without directly confirming or refuting this specific claim.",
            )
        if has_confirm_cue and not article_negated:
            return (
                "CONTRADICTS",
                "Claim asserts a negative/cancellation/exit, while the trusted report indicates confirmation or continuation.",
            )
        if article_negated:
            return (
                "CORROBORATES",
                "Trusted source reports matching negative/cancellation/exit details aligned with the claim.",
            )
        if has_rumor_cue:
            return (
                "RELATED",
                "Trusted source discusses the topic/speculation without directly confirming or refuting the negative claim.",
            )
        return (
            "RELATED",
            "Trusted source covers the same subject/event but does not directly confirm the specific negative claim.",
        )

    # Claim is affirmative
    if has_rumor_cue and not has_confirm_cue:
        return (
            "RELATED",
            "Trusted source frames the topic as speculation, review, or an unconfirmed question.",
        )

    # Check if trusted article explicitly denies/negates an affirmative claim
    if article_negated and any(
        neg in focus_lower
        for neg in ("not true", "did not", "will not", "won't", "no plans", "denied", "denies", "never ", "false")
    ):
        return (
            "CONTRADICTS",
            "Trusted source explicitly negates or denies the affirmative claim.",
        )

    return (
        "CORROBORATES",
        "Trusted source reports aligned coverage matching the key entities and topic of the claim.",
    )


def scrape_article_excerpt(
    url: str,
    trusted_domains: Sequence[str],
    timeout: int = 5,
    session: Optional[requests.Session] = None,
) -> str:
    """Politely scrape meta description and lead paragraphs from a trusted article URL.

    Enforces domain allow-listing (trusted_domains only) and returns '' cleanly
    if the remote site returns 403/paywall/non-HTML or times out.
    """
    if not url or not _is_trusted_url(url, trusted_domains):
        return ""
    http = session or requests
    try:
        resp = http.get(url, headers=_HTTP_HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code != 200:
            return ""
        content_type = resp.headers.get("Content-Type", "").lower()
        if "html" not in content_type and "xml" not in content_type:
            return ""

        soup = BeautifulSoup(resp.text[:180_000], "html.parser")
        parts: List[str] = []

        meta_desc = soup.find("meta", attrs={"name": "description"}) or soup.find(
            "meta", attrs={"property": "og:description"}
        )
        if meta_desc and meta_desc.get("content"):
            desc_text = _strip_html(str(meta_desc["content"]))
            if len(desc_text) >= 30:
                parts.append(desc_text)

        for p in soup.find_all("p"):
            txt = re.sub(r"\s+", " ", p.get_text(" ", strip=True)).strip()
            if len(txt) < 55:
                continue
            low = txt.lower()
            if any(skip in low for skip in ("cookie", "subscribe", "sign up", "all rights reserved", "javascript")):
                continue
            if txt not in parts:
                parts.append(txt)
            if len(parts) >= 3:
                break

        return " ".join(parts)[:1100]
    except Exception as exc:
        logger.debug("Excerpt scrape skipped for %s: %s", url, exc)
        return ""


def _fetch_bing_rss_for_source(
    source: Dict[str, str],
    search_query: str,
    timeout: int = config.WEB_VERIFY_TIMEOUT,
    session: Optional[requests.Session] = None,
) -> Tuple[bool, List[Dict[str, str]]]:
    """Fetch structured news items for a single trusted domain via Bing News RSS."""
    domain = source["domain"]
    q = urllib.parse.quote_plus(f"{search_query} site:{domain}")
    url = f"https://www.bing.com/news/search?q={q}&format=rss"
    http = session or requests
    try:
        resp = http.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        items: List[Dict[str, str]] = []
        for item in root.findall("./channel/item")[: config.WEB_MAX_ITEMS_PER_SOURCE * 2]:
            title = _strip_html(item.findtext("title") or "")
            snippet = _strip_html(item.findtext("description") or "")
            raw_link = (item.findtext("link") or "").strip()
            direct_url = extract_direct_url(raw_link)
            published = (item.findtext("pubDate") or "").strip()
            if title and direct_url:
                items.append(
                    {
                        "title": title,
                        "snippet": snippet,
                        "url": direct_url,
                        "published": published,
                        "via": "bing_rss",
                    }
                )
        return True, items
    except Exception as exc:
        logger.warning("Bing RSS fetch failed for %s: %s", domain, exc)
        return False, []


def _fetch_google_rss_batch(
    batch_sources: Sequence[Dict[str, str]],
    search_query: str,
    timeout: int = config.WEB_VERIFY_TIMEOUT,
    session: Optional[requests.Session] = None,
) -> Dict[str, List[Dict[str, str]]]:
    """Fetch batched OR site-scoped results via Google News RSS (2 calls for 10 sites)."""
    grouped: Dict[str, List[Dict[str, str]]] = {s["id"]: [] for s in batch_sources}
    site_clause = " OR ".join(f"site:{s['domain']}" for s in batch_sources)
    q = urllib.parse.quote_plus(f"{search_query} ({site_clause})")
    url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
    http = session or requests
    try:
        resp = http.get(url, headers=_HTTP_HEADERS, timeout=timeout)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for item in root.findall("./channel/item"):
            src_el = item.find("source")
            src_url = (src_el.attrib.get("url", "") if src_el is not None else "").lower()
            src_name = (src_el.text or "").lower() if src_el is not None else ""
            matched_source = None
            for s in batch_sources:
                if s["domain"] in src_url or s["name"].lower() in src_name:
                    matched_source = s
                    break
            if matched_source is None:
                continue
            if len(grouped[matched_source["id"]]) >= config.WEB_MAX_ITEMS_PER_SOURCE:
                continue
            raw_title = _strip_html(item.findtext("title") or "")
            # Strip trailing " - Publisher" suffix added by Google News RSS
            title = re.sub(r"\s+-\s+[^-]+$", "", raw_title).strip() or raw_title
            snippet = _strip_html(item.findtext("description") or "")
            link = (item.findtext("link") or "").strip()
            published = (item.findtext("pubDate") or "").strip()
            if title and link:
                grouped[matched_source["id"]].append(
                    {
                        "title": title,
                        "snippet": snippet,
                        "url": link,
                        "published": published,
                        "via": "google_rss",
                    }
                )
    except Exception as exc:
        logger.debug("Google RSS batch failed: %s", exc)
    return grouped


def screen_all_trusted_sources(
    query: str,
    title: str = "",
    sources: Optional[Sequence[Dict[str, str]]] = None,
    scrape_excerpts: bool = True,
    timeout: int = config.WEB_VERIFY_TIMEOUT,
    fetcher: Optional[Callable[[Dict[str, str], str], Tuple[bool, List[Dict[str, str]]]]] = None,
) -> Dict[str, Any]:
    """Screen all 10 predefined trusted websites for a user's news query or article.

    Args:
        query: User news query or article body.
        title: Optional headline/title.
        sources: Optional override list of trusted source dicts (defaults to 10 in config.py).
        scrape_excerpts: Whether to enrich top matched trusted URLs via BeautifulSoup.
        timeout: Per-request HTTP timeout in seconds.
        fetcher: Optional injectable per-source fetcher for offline unit testing.

    Returns:
        Structured web verification payload with per-source status, matched articles,
        corroboration/contradiction counts, and web verdict.
    """
    active_sources = list(sources) if sources is not None else list(config.TRUSTED_NEWS_SOURCES)
    claim_text = f"{title.strip()} {query.strip()}".strip() if title and title.strip() else query.strip()
    search_query = extract_search_query(query, title=title)
    trusted_domains = [s["domain"] for s in active_sources]

    informative_tokens, _ = _extract_claim_tokens(claim_text)
    min_matched_terms = 1 if len(informative_tokens) <= 2 else 2
    min_relevance = 0.50 if len(informative_tokens) <= 3 else 0.35

    raw_by_source: Dict[str, List[Dict[str, str]]] = {s["id"]: [] for s in active_sources}
    reachable_map: Dict[str, bool] = {s["id"]: False for s in active_sources}

    if fetcher is not None:
        for src in active_sources:
            ok, items = fetcher(src, search_query)
            reachable_map[src["id"]] = ok
            raw_by_source[src["id"]].extend(items)
    else:
        with requests.Session() as session:
            # 1. Query all 10 trusted sources via Bing News RSS + 2 Google News OR-batches in parallel
            mid = max(1, len(active_sources) // 2)
            batches = [active_sources[:mid], active_sources[mid:]] if len(active_sources) > 1 else [active_sources]

            with concurrent.futures.ThreadPoolExecutor(max_workers=config.WEB_VERIFY_MAX_WORKERS) as executor:
                bing_futures = {
                    executor.submit(_fetch_bing_rss_for_source, src, search_query, timeout, session): src
                    for src in active_sources
                }
                google_futures = [
                    executor.submit(_fetch_google_rss_batch, batch, search_query, timeout, session)
                    for batch in batches
                    if batch
                ]

                for fut, src in bing_futures.items():
                    ok, items = fut.result()
                    reachable_map[src["id"]] = ok
                    raw_by_source[src["id"]].extend(items)

                for g_fut in google_futures:
                    grouped = g_fut.result()
                    for sid, g_items in grouped.items():
                        if g_items:
                            reachable_map[sid] = True
                            raw_by_source[sid].extend(g_items)

            # 2. Score relevance & deduplicate per source before optional HTML scraping
            candidate_articles: List[Tuple[float, str, Dict[str, Any]]] = []
            filtered_by_source: Dict[str, List[Dict[str, Any]]] = {}

            for src in active_sources:
                sid = src["id"]
                seen_titles: set[str] = set()
                relevant_items: List[Dict[str, Any]] = []
                for item in raw_by_source[sid]:
                    norm_title = re.sub(r"[^a-z0-9]+", " ", item["title"].lower()).strip()
                    if not norm_title or norm_title in seen_titles:
                        continue
                    seen_titles.add(norm_title)

                    rel_score, matched_terms = compute_relevance_score(
                        claim_text, f"{item['title']} {item.get('snippet', '')}"
                    )
                    if rel_score >= min_relevance and len(matched_terms) >= min_matched_terms:
                        enriched = {
                            **item,
                            "relevance_score": rel_score,
                            "matched_terms": matched_terms,
                            "scraped_excerpt": "",
                        }
                        relevant_items.append(enriched)

                relevant_items.sort(key=lambda x: x["relevance_score"], reverse=True)
                top_items = relevant_items[: config.WEB_MAX_ITEMS_PER_SOURCE]
                filtered_by_source[sid] = top_items
                for art in top_items:
                    if _is_trusted_url(art["url"], trusted_domains):
                        candidate_articles.append((art["relevance_score"], sid, art))

            # 3. Politely scrape full lead paragraphs from the top matched trusted articles
            if scrape_excerpts and candidate_articles:
                candidate_articles.sort(key=lambda x: x[0], reverse=True)
                to_scrape = [art for _, _, art in candidate_articles[: config.WEB_SCRAPE_TOP_N]]
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_scrape)) as scrape_ex:
                    s_futs = {
                        scrape_ex.submit(scrape_article_excerpt, art["url"], trusted_domains, 5, session): art
                        for art in to_scrape
                    }
                    for fut, art in s_futs.items():
                        excerpt = fut.result()
                        if excerpt:
                            art["scraped_excerpt"] = excerpt

    # When using an injected test fetcher, run the same relevance filtering step
    if fetcher is not None:
        filtered_by_source = {}
        for src in active_sources:
            sid = src["id"]
            seen_titles = set()
            relevant_items = []
            for item in raw_by_source[sid]:
                norm_title = re.sub(r"[^a-z0-9]+", " ", item["title"].lower()).strip()
                if not norm_title or norm_title in seen_titles:
                    continue
                seen_titles.add(norm_title)
                rel_score, matched_terms = compute_relevance_score(
                    claim_text, f"{item['title']} {item.get('snippet', '')}"
                )
                if rel_score >= min_relevance and len(matched_terms) >= min_matched_terms:
                    relevant_items.append(
                        {
                            **item,
                            "relevance_score": rel_score,
                            "matched_terms": matched_terms,
                            "scraped_excerpt": item.get("scraped_excerpt", ""),
                        }
                    )
            relevant_items.sort(key=lambda x: x["relevance_score"], reverse=True)
            filtered_by_source[sid] = relevant_items[: config.WEB_MAX_ITEMS_PER_SOURCE]

    # 4. Run stance analysis per article & aggregate per-source status
    source_results: List[Dict[str, Any]] = []
    corroborating_sources = 0
    contradicting_sources = 0
    related_sources = 0
    matched_articles_flat: List[Dict[str, Any]] = []

    for src in active_sources:
        sid = src["id"]
        articles = filtered_by_source.get(sid, [])
        for art in articles:
            body_for_stance = art.get("scraped_excerpt") or art.get("snippet", "")
            stance, reason = analyze_article_stance(
                claim_text=claim_text,
                article_title=art["title"],
                article_body=body_for_stance,
                source_id=sid,
            )
            art["stance"] = stance
            art["stance_reason"] = reason
            art["source_name"] = src["name"]
            art["source_domain"] = src["domain"]
            art["source_category"] = src["category"]
            matched_articles_flat.append(art)

        if not reachable_map.get(sid, False) and not articles:
            status = "UNAVAILABLE"
        elif not articles:
            status = "NO_MATCH"
        else:
            stances = [a["stance"] for a in articles]
            if "CONTRADICTS" in stances:
                status = "CONTRADICTED"
                contradicting_sources += 1
            elif "CORROBORATES" in stances:
                status = "CORROBORATED"
                corroborating_sources += 1
            else:
                status = "RELATED"
                related_sources += 1

        source_results.append(
            {
                "id": sid,
                "name": src["name"],
                "domain": src["domain"],
                "category": src["category"],
                "homepage": src["homepage"],
                "status": status,
                "match_count": len(articles),
                "articles": articles,
            }
        )

    matched_articles_flat.sort(
        key=lambda a: (
            2 if a["stance"] == "CONTRADICTS" else (1 if a["stance"] == "CORROBORATES" else 0),
            a["relevance_score"],
        ),
        reverse=True,
    )

    sources_reachable = sum(1 for v in reachable_map.values() if v)
    total_sources = len(active_sources)

    if sources_reachable == 0:
        web_verdict = "OFFLINE"
        web_summary = (
            "Live web screening could not reach the predefined trusted news sources "
            "(network unavailable or blocked). Falling back to the local NLP/ML model."
        )
    elif contradicting_sources > 0 and corroborating_sources == 0:
        web_verdict = "CONTRADICTED"
        web_summary = (
            f"{contradicting_sources} of {total_sources} trusted sources contradict or debunk this claim."
        )
    elif corroborating_sources > 0 and contradicting_sources == 0:
        web_verdict = "CORROBORATED"
        web_summary = (
            f"{corroborating_sources} of {total_sources} trusted sources corroborate this news story"
            + (f" ({related_sources} additional related)." if related_sources else ".")
        )
    elif corroborating_sources > 0 and contradicting_sources > 0:
        web_verdict = "MIXED"
        web_summary = (
            f"Conflicting coverage across trusted sources: {corroborating_sources} corroborating vs. "
            f"{contradicting_sources} contradicting."
        )
    elif related_sources > 0:
        web_verdict = "UNVERIFIED"
        web_summary = (
            f"{related_sources} of {total_sources} trusted sources discuss the broader topic/rumor, "
            "but none directly confirmed this specific claim."
        )
    else:
        web_verdict = "NO_COVERAGE"
        web_summary = (
            f"None of the {total_sources} predefined trusted news sources had matching coverage "
            f"for query '{search_query}'."
        )

    return {
        "search_query_used": search_query,
        "total_sources_screened": total_sources,
        "sources_reachable": sources_reachable,
        "corroborating_sources": corroborating_sources,
        "contradicting_sources": contradicting_sources,
        "related_sources": related_sources,
        "web_verdict": web_verdict,
        "web_summary": web_summary,
        "source_results": source_results,
        "matched_articles": matched_articles_flat,
    }
