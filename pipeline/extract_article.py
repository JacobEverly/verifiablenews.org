#!/usr/bin/env python3
"""
Extract article body text from fetched news articles.

Uses trafilatura (primary) with newspaper3k as fallback to fetch the
full article URL and extract the main body text.

Usage:
    python pipeline/extract_article.py pipeline/articles/FILENAME.json
    python pipeline/extract_article.py --all    # Process all unextracted articles
    python pipeline/extract_article.py --help
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from glob import glob

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

ARTICLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "articles")


def extract_with_trafilatura(url: str) -> str | None:
    """Extract article text using trafilatura."""
    try:
        import trafilatura

        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return None
        text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
        return text
    except Exception as e:
        log.debug("trafilatura failed for %s: %s", url, e)
        return None


def extract_with_newspaper(url: str) -> str | None:
    """Extract article text using newspaper3k as fallback."""
    try:
        from newspaper import Article

        article = Article(url)
        article.download()
        article.parse()
        return article.text if article.text else None
    except Exception as e:
        log.debug("newspaper3k failed for %s: %s", url, e)
        return None


def extract_article(article_path: str) -> bool:
    """
    Extract body text for a single article JSON file.
    Returns True if extraction succeeded, False otherwise.
    """
    with open(article_path) as f:
        article = json.load(f)

    if article.get("body_text"):
        log.info("  Already extracted: %s", article.get("title", "")[:60])
        return True

    url = article.get("sourceUrl", "")
    if not url:
        log.warning("  No sourceUrl in %s", article_path)
        return False

    log.info("  Extracting: %s", article.get("title", "")[:60])

    # Try trafilatura first, then newspaper3k
    text = extract_with_trafilatura(url)
    extractor = "trafilatura"
    if not text:
        text = extract_with_newspaper(url)
        extractor = "newspaper3k"

    if not text or len(text.strip()) < 50:
        log.warning("  Failed to extract text from %s", url)
        article["extractionError"] = "Could not extract meaningful text"
        with open(article_path, "w") as f:
            json.dump(article, f, indent=2)
        return False

    article["body_text"] = text.strip()
    article["extractor"] = extractor
    with open(article_path, "w") as f:
        json.dump(article, f, indent=2)

    log.info("  Extracted %d chars via %s", len(article["body_text"]), extractor)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Extract article body text from fetched news article JSON files."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Article JSON file(s) to process",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process all unextracted articles in the articles/ directory",
    )
    args = parser.parse_args()

    if not args.files and not args.all:
        parser.print_help()
        sys.exit(1)

    if args.all:
        files = sorted(glob(os.path.join(ARTICLES_DIR, "*.json")))
        log.info("Processing %d article files", len(files))
    else:
        files = args.files

    success = 0
    failed = 0
    for path in files:
        if not os.path.exists(path):
            log.error("File not found: %s", path)
            failed += 1
            continue
        if extract_article(path):
            success += 1
        else:
            failed += 1

    log.info("Done. %d extracted, %d failed.", success, failed)
    print(json.dumps({"extracted": success, "failed": failed}))


if __name__ == "__main__":
    main()
