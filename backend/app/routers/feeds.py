"""POST /api/fetch-feeds endpoint."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter

from ..models import FetchFeedsResponse
from ..services.pipeline import fetch_all_feeds, get_pipeline_articles
from ..storage import articles_store

log = logging.getLogger(__name__)

router = APIRouter()


@router.post("/fetch-feeds", response_model=FetchFeedsResponse)
def fetch_feeds():
    """Fetch all configured RSS feeds and import new articles into storage."""
    new_count, skipped_from_feeds = fetch_all_feeds(limit=10)

    # Import pipeline articles into our backend storage
    pipeline_articles = get_pipeline_articles()
    imported = 0
    skipped = 0
    for pa in pipeline_articles:
        url = pa.get("sourceUrl", "")
        if not url:
            continue
        # Check if already in storage by URL
        existing = articles_store.find_by("sourceUrl", url)
        if existing:
            skipped += 1
            continue
        article_id = str(uuid.uuid4())
        articles_store.put(article_id, {
            "id": article_id,
            "title": pa.get("title", "Untitled"),
            "sourceName": pa.get("sourceName", "Unknown"),
            "sourceUrl": url,
            "publishDate": pa.get("publishDate", ""),
            "bodyText": pa.get("body_text"),
            "tokenCount": pa.get("token_count"),
            "createdAt": datetime.now(timezone.utc).isoformat(),
        })
        imported += 1

    log.info("Feed fetch: %d new from RSS, %d imported to storage, %d skipped", new_count, imported, skipped)
    return FetchFeedsResponse(newArticles=imported + new_count, skipped=skipped + skipped_from_feeds)
