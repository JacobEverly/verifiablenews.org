"""Article endpoints: GET/POST /api/articles, GET /api/articles/:id."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from ..config import DEFAULT_MODEL
from ..models import (
    ArticleDetailResponse,
    ArticleListResponse,
    ArticleWithSummary,
    SubmitArticleRequest,
    SubmitArticleResponse,
)
from ..services.inference import run_inference_background
from ..services.pipeline import extract_article_content, tokenize_text
from ..storage import articles_store, summaries_store

log = logging.getLogger(__name__)

router = APIRouter()


@router.get("/articles", response_model=ArticleListResponse)
def list_articles(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status: Optional[str] = Query(None),
    source: Optional[str] = Query(None),
):
    all_articles = articles_store.get_all()

    # Build article+summary pairs
    pairs: list[dict] = []
    for article in all_articles.values():
        summaries = summaries_store.find_by("articleId", article["id"])
        # Prefer latest summary (most recent createdAt)
        if summaries:
            summaries.sort(key=lambda s: s.get("createdAt", ""), reverse=True)
        summary = summaries[0] if summaries else None

        # Filter by summary status
        if status:
            if summary is None and status != "none":
                continue
            if summary and summary.get("status") != status:
                continue

        # Filter by source
        if source and article.get("sourceName") != source:
            continue

        pairs.append({"article": article, "summary": summary})

    # Sort by createdAt descending
    pairs.sort(key=lambda p: p["article"].get("createdAt", ""), reverse=True)

    total = len(pairs)
    page = pairs[offset : offset + limit]

    return ArticleListResponse(
        articles=[ArticleWithSummary(**p) for p in page],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/articles/{article_id}", response_model=ArticleDetailResponse)
def get_article(article_id: str):
    article = articles_store.get(article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")

    summaries = summaries_store.find_by("articleId", article_id)
    if summaries:
        summaries.sort(key=lambda s: s.get("createdAt", ""), reverse=True)
    summary = summaries[0] if summaries else None

    return ArticleDetailResponse(article=article, summary=summary)


@router.post("/articles", response_model=SubmitArticleResponse, status_code=201)
def submit_article(req: SubmitArticleRequest):
    # Check for duplicate URL
    existing = articles_store.find_by("sourceUrl", req.url)
    if existing:
        raise HTTPException(
            status_code=409,
            detail={"error": "Article already exists", "articleId": existing[0]["id"]},
        )

    # Extract body text and title
    log.info("Extracting body text from %s", req.url)
    body_text, html_title = extract_article_content(req.url)

    if not body_text:
        raise HTTPException(
            status_code=422,
            detail="Could not extract article text from this URL.",
        )

    # Tokenize
    input_tokens = tokenize_text(body_text)
    token_count = len(input_tokens)

    # Determine title: prefer HTML og:title/title, fall back to first line
    title = html_title or f"Article from {req.url[:60]}"

    # Create article
    article_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    article = {
        "id": article_id,
        "title": title,
        "sourceName": _guess_source(req.url),
        "sourceUrl": req.url,
        "publishDate": "",
        "bodyText": body_text,
        "tokenCount": token_count,
        "createdAt": now,
    }

    articles_store.put(article_id, article)

    # Create pending summary
    summary_id = str(uuid.uuid4())
    summary = {
        "id": summary_id,
        "articleId": article_id,
        "summaryText": "",
        "modelName": "Qwen2.5-0.5B-Instruct",
        "status": "pending",
        "proof": None,
        "createdAt": now,
        "completedAt": None,
    }
    summaries_store.put(summary_id, summary)

    # Start background inference
    run_inference_background(
        summary_id=summary_id,
        article_id=article_id,
        input_tokens=input_tokens,
        body_text=body_text,
        model_key=DEFAULT_MODEL,
        dev_mode=req.devMode,
    )

    return SubmitArticleResponse(article=article, summary=summary)


def _guess_source(url: str) -> str:
    """Guess source name from URL domain."""
    sources = {
        "apnews.com": "AP News",
        "reuters.com": "Reuters",
        "bbc.com": "BBC",
        "bbc.co.uk": "BBC",
        "npr.org": "NPR",
        "theguardian.com": "The Guardian",
        "aljazeera.com": "Al Jazeera",
        "nbcnews.com": "NBC News",
        "cnn.com": "CNN",
        "nytimes.com": "New York Times",
        "washingtonpost.com": "Washington Post",
        "foxnews.com": "Fox News",
        "abcnews.go.com": "ABC News",
        "cbsnews.com": "CBS News",
        "politico.com": "Politico",
        "kyivpost.com": "Kyiv Post",
        "slate.com": "Slate",
        "dailywire.com": "Daily Wire",
        "texastribune.org": "Texas Tribune",
    }
    for domain, name in sources.items():
        if domain in url:
            return name
    return "Other"
