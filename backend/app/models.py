"""Pydantic models matching API.md contract."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel


class ProofDetails(BaseModel):
    cycleCount: int
    executionTimeSeconds: float
    segments: int
    receiptHash: str
    inputHash: str
    imageId: str
    journalHash: str
    devMode: bool


class Article(BaseModel):
    id: str
    title: str
    sourceName: str
    sourceUrl: str
    publishDate: str
    bodyText: Optional[str] = None
    tokenCount: Optional[int] = None
    createdAt: str


class Summary(BaseModel):
    id: str
    articleId: str
    summaryText: str
    modelName: str
    status: Literal["pending", "running", "completed", "failed"]
    proof: Optional[ProofDetails] = None
    createdAt: str
    completedAt: Optional[str] = None
    error: Optional[str] = None


class ArticleWithSummary(BaseModel):
    article: Article
    summary: Optional[Summary] = None


# Request models

class SubmitArticleRequest(BaseModel):
    url: str
    devMode: bool = True


class SummarizeRequest(BaseModel):
    model: str = "qwen05"
    devMode: bool = False


# Response models

class ArticleListResponse(BaseModel):
    articles: List[ArticleWithSummary]
    total: int
    limit: int
    offset: int


class ArticleDetailResponse(BaseModel):
    article: Article
    summary: Optional[Summary] = None


class SubmitArticleResponse(BaseModel):
    article: Article
    summary: Summary


class SummaryResponse(BaseModel):
    summary: Summary


class FetchFeedsResponse(BaseModel):
    newArticles: int
    skipped: int


class HealthResponse(BaseModel):
    status: str
    models: Dict
    articleCount: int
    summaryCount: int


class ErrorResponse(BaseModel):
    error: str
    articleId: Optional[str] = None
