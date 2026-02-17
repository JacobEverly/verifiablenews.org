"""Wrappers around pipeline/ scripts for article ingestion."""
from __future__ import annotations

import logging
import sys
import os
from typing import List, Optional, Tuple

from ..config import PIPELINE_DIR

log = logging.getLogger(__name__)

# Add pipeline dir to sys.path so we can import its modules
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)


def fetch_all_feeds(limit: Optional[int] = None) -> Tuple[int, int]:
    """Fetch all RSS feeds. Returns (new_count, skipped_count)."""
    from fetch_news import FEEDS, fetch_feed, save_article

    total_new = 0
    total_skipped = 0
    for source_name, feed_url in FEEDS.items():
        try:
            articles = fetch_feed(source_name, feed_url, limit=limit)
        except Exception as e:
            log.error("Failed to fetch %s: %s", source_name, e)
            continue
        for article in articles:
            if save_article(article):
                total_new += 1
            else:
                total_skipped += 1
    return total_new, total_skipped


def extract_article_content(url: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract article body text and title from a URL.

    Returns (body_text, title). Uses requests with a browser User-Agent to
    fetch HTML, then extracts with trafilatura/newspaper.
    """
    import re
    import requests
    import trafilatura

    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36"
    }
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        html = resp.text
    except Exception as e:
        log.error("Failed to fetch %s: %s", url, e)
        return None, None

    # Extract title from og:title or <title> tag
    title = None
    og_match = re.search(r'<meta\s+(?:property|name)=["\']og:title["\']\s+content=["\']([^"\']+)["\']', html)
    if not og_match:
        og_match = re.search(r'content=["\']([^"\']+)["\']\s+(?:property|name)=["\']og:title["\']', html)
    if og_match:
        title = og_match.group(1).strip()
    else:
        title_match = re.search(r'<title[^>]*>([^<]+)</title>', html)
        if title_match:
            title = title_match.group(1).strip()

    # Try trafilatura on downloaded HTML
    text = trafilatura.extract(html, include_comments=False, include_tables=False)
    if text and len(text.strip()) >= 50:
        return text.strip(), title

    # Fallback: newspaper3k
    try:
        from newspaper import Article as NArticle
        article = NArticle(url)
        article.download(input_html=html)
        article.parse()
        if not title and article.title:
            title = article.title
        if article.text and len(article.text.strip()) >= 50:
            return article.text.strip(), title
    except Exception as e:
        log.debug("newspaper3k fallback failed: %s", e)

    return None, title


def extract_body_text(url: str) -> Optional[str]:
    """Extract article body text from a URL (compat wrapper)."""
    text, _ = extract_article_content(url)
    return text


def tokenize_text(text: str, max_article_tokens: int = 200) -> List[int]:
    """Tokenize text with chat template for Qwen2.5 inference.

    Applies the system prompt + user/assistant chat template, truncating
    the article to max_article_tokens before wrapping.
    Returns the full token sequence ready for the host binary.
    """
    from prepare_tokens import prepare_tokens

    return prepare_tokens(text)


def get_pipeline_articles() -> List[dict]:
    """Read all article JSON files from pipeline/articles/."""
    import json
    from glob import glob

    articles_dir = os.path.join(PIPELINE_DIR, "articles")
    results = []
    for path in sorted(glob(os.path.join(articles_dir, "*.json"))):
        if path.endswith(".tokens.json"):
            continue
        try:
            with open(path) as f:
                data = json.load(f)
            if isinstance(data, dict) and data.get("sourceUrl"):
                results.append(data)
        except Exception:
            continue
    return results
