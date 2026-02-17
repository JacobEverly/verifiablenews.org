#!/usr/bin/env python3
"""
Fetch news articles from RSS feeds and save as JSON files.

Usage:
    python pipeline/fetch_news.py              # Fetch all feeds
    python pipeline/fetch_news.py --limit 5    # Limit to 5 articles per source
    python pipeline/fetch_news.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

FEEDS = {
    "AP News": "https://rsshub.app/apnews/topics/apf-topnews",
    "Reuters": "https://www.reutersagency.com/feed/",
    "BBC": "http://feeds.bbci.co.uk/news/rss.xml",
    "NPR": "https://feeds.npr.org/1001/rss.xml",
    "The Guardian": "https://www.theguardian.com/world/rss",
    "Al Jazeera": "https://www.aljazeera.com/xml/rss/all.xml",
}

ARTICLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "articles")


def url_hash(url: str) -> str:
    """Deterministic short hash of a URL for use as filename."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def article_path(url: str) -> str:
    return os.path.join(ARTICLES_DIR, f"{url_hash(url)}.json")


def fetch_feed(source_name: str, feed_url: str, limit: int | None = None) -> list[dict]:
    """Parse a single RSS feed and return article dicts."""
    import feedparser

    log.info("Fetching %s: %s", source_name, feed_url)
    try:
        feed = feedparser.parse(feed_url)
    except Exception as e:
        log.error("Failed to parse %s: %s", source_name, e)
        return []

    if feed.bozo and not feed.entries:
        log.warning("Feed %s returned errors and no entries: %s", source_name, feed.bozo_exception)
        return []

    articles = []
    entries = feed.entries[:limit] if limit else feed.entries
    for entry in entries:
        link = entry.get("link", "")
        if not link:
            continue

        published = ""
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            try:
                published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc).isoformat()
            except Exception:
                published = entry.get("published", "")
        elif hasattr(entry, "published"):
            published = entry.published

        articles.append({
            "title": entry.get("title", "").strip(),
            "sourceUrl": link.strip(),
            "sourceName": source_name,
            "publishDate": published,
            "fetchedAt": datetime.now(timezone.utc).isoformat(),
        })

    log.info("  Found %d articles from %s", len(articles), source_name)
    return articles


def save_article(article: dict) -> bool:
    """Save article JSON to disk. Returns True if new, False if already exists."""
    path = article_path(article["sourceUrl"])
    if os.path.exists(path):
        return False
    os.makedirs(ARTICLES_DIR, exist_ok=True)
    with open(path, "w") as f:
        json.dump(article, f, indent=2)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Fetch news articles from RSS feeds and save as JSON."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max articles to fetch per source (default: all)",
    )
    args = parser.parse_args()

    total_new = 0
    total_skipped = 0

    for source_name, feed_url in FEEDS.items():
        articles = fetch_feed(source_name, feed_url, limit=args.limit)
        for article in articles:
            if save_article(article):
                total_new += 1
                log.info("  NEW: %s", article["title"][:80])
            else:
                total_skipped += 1

    log.info("Done. %d new articles saved, %d already existed.", total_new, total_skipped)
    print(json.dumps({"new": total_new, "skipped": total_skipped}))


if __name__ == "__main__":
    main()
