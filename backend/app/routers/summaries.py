"""Summary endpoints: POST /api/articles/:id/summarize, GET /api/summaries/:id."""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException

from ..config import DEFAULT_MODEL, MODELS
from ..models import SummarizeRequest, SummaryResponse
from ..services.inference import run_inference_background
from ..services.pipeline import tokenize_text
from ..storage import articles_store, summaries_store

log = logging.getLogger(__name__)

router = APIRouter()


@router.post("/articles/{article_id}/summarize", response_model=SummaryResponse, status_code=202)
def summarize_article(article_id: str, req: SummarizeRequest = SummarizeRequest()):
    article = articles_store.get(article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")

    if req.model not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model}")

    body_text = article.get("bodyText", "")
    if not body_text:
        raise HTTPException(status_code=400, detail="Article has no body text. Cannot summarize.")

    # Tokenize
    input_tokens = tokenize_text(body_text)

    # Create summary
    now = datetime.now(timezone.utc).isoformat()
    summary_id = str(uuid.uuid4())
    model_info = MODELS[req.model]
    summary = {
        "id": summary_id,
        "articleId": article_id,
        "summaryText": "",
        "modelName": model_info["displayName"],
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
        model_key=req.model,
        dev_mode=req.devMode,
    )

    return SummaryResponse(summary=summary)


@router.get("/summaries/{summary_id}", response_model=SummaryResponse)
def get_summary(summary_id: str):
    summary = summaries_store.get(summary_id)
    if summary is None:
        raise HTTPException(status_code=404, detail="Summary not found")
    return SummaryResponse(summary=summary)
