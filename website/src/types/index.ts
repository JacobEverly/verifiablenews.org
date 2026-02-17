// === API Types ===
// See /API.md for full contract documentation
// Base URL: http://localhost:8000/api

export interface Article {
  id: string;
  title: string;
  sourceName: string;
  sourceUrl: string;
  publishDate: string;
  bodyText: string | null;
  tokenCount: number | null;
  createdAt: string;
}

export interface ProofDetails {
  cycleCount: number;
  executionTimeSeconds: number;
  segments: number;
  receiptHash: string;
  inputHash: string;
  imageId: string;
  journalHash: string;
  devMode: boolean;
}

export type SummaryStatus = "pending" | "running" | "completed" | "failed";

export interface Summary {
  id: string;
  articleId: string;
  summaryText: string;
  modelName: string;
  status: SummaryStatus;
  proof: ProofDetails | null;
  createdAt: string;
  completedAt: string | null;
  error?: string;
}

export interface ArticleWithSummary {
  article: Article;
  summary: Summary | null;
}

// === API Response Types ===

export interface ArticleListResponse {
  articles: ArticleWithSummary[];
  total: number;
  limit: number;
  offset: number;
}

export interface ArticleDetailResponse {
  article: Article;
  summary: Summary | null;
}

export interface SubmitArticleResponse {
  article: Article;
  summary: Summary;
}

export interface FetchFeedsResponse {
  newArticles: number;
  skipped: number;
}

export interface HealthResponse {
  status: string;
  models: Record<string, { available: boolean; weightsPath: string }>;
  articleCount: number;
  summaryCount: number;
}

export interface ApiError {
  error: string;
  articleId?: string;
}
