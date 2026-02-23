# Verifiable AI News — API Contract

Base URL: `http://localhost:8000/api`

All responses are JSON. Dates are ISO-8601. IDs are UUIDs.

---

## Types

### Article

```typescript
interface Article {
  id: string;                  // UUID
  title: string;
  sourceName: string;          // "AP News", "Reuters", etc.
  sourceUrl: string;           // Original article URL
  publishDate: string;         // ISO-8601
  bodyText: string | null;     // Extracted article text (null if not yet extracted)
  tokenCount: number | null;   // Number of tokens after tokenization
  createdAt: string;           // ISO-8601, when we ingested it
}
```

### Summary

```typescript
interface Summary {
  id: string;                  // UUID
  articleId: string;           // FK to Article
  summaryText: string;         // The AI-generated summary
  modelName: string;           // "Qwen2.5-0.5B-Instruct"
  status: "pending" | "running" | "completed" | "failed";
  proof: ProofDetails | null;  // null until completed
  createdAt: string;           // ISO-8601
  completedAt: string | null;  // ISO-8601
}
```

### ProofDetails

```typescript
interface ProofDetails {
  cycleCount: number;          // e.g. 31000000000
  executionTimeSeconds: number;
  segments: number;
  receiptHash: string;         // "0x..."
  inputHash: string;           // SHA-256 of article body text
  imageId: string;             // RISC Zero image ID (identifies the exact program)
  journalHash: string;         // Hash of committed journal data
  devMode: boolean;            // true = no real proof generated
}
```

### ArticleWithSummary (list view)

```typescript
interface ArticleWithSummary {
  article: Article;
  summary: Summary | null;     // null if no summary requested yet
}
```

---

## Endpoints

### GET /api/articles

List all articles with their latest summary (if any).

**Query params:**
| Param    | Type   | Default | Description                        |
|----------|--------|---------|------------------------------------|
| limit    | int    | 20      | Max results (1-100)                |
| offset   | int    | 0       | Pagination offset                  |
| status   | string | —       | Filter by summary status           |
| source   | string | —       | Filter by sourceName               |

**Response: 200**
```json
{
  "articles": [ArticleWithSummary],
  "total": 42,
  "limit": 20,
  "offset": 0
}
```

---

### GET /api/articles/:id

Get a single article with full summary and proof details.

**Response: 200**
```json
{
  "article": Article,
  "summary": Summary | null
}
```

**Response: 404**
```json
{ "error": "Article not found" }
```

---

### POST /api/articles

Submit a new article URL for ingestion and summarization.

**Request body:**
```json
{
  "url": "https://apnews.com/article/..."
}
```

**Response: 201**
```json
{
  "article": Article,
  "summary": Summary   // status will be "pending"
}
```

**Response: 409** (article URL already exists)
```json
{
  "error": "Article already exists",
  "articleId": "existing-uuid"
}
```

---

### POST /api/articles/:id/summarize

Trigger summarization for an existing article that doesn't have a summary yet (or retry a failed one).

**Request body (optional):**
```json
{
  "model": "qwen05",          // default: "qwen05"
  "devMode": true              // default: false
}
```

**Response: 202**
```json
{
  "summary": Summary           // status will be "pending" or "running"
}
```

---

### GET /api/summaries/:id

Get a specific summary by its ID (useful for polling status).

**Response: 200**
```json
{
  "summary": Summary
}
```

---

### POST /api/fetch-feeds

Trigger a fetch of all configured RSS feeds. Returns newly discovered articles.

**Response: 200**
```json
{
  "newArticles": number,
  "skipped": number
}
```

---

### GET /api/health

**Response: 200**
```json
{
  "status": "ok",
  "models": {
    "qwen05": { "available": true, "weightsPath": "/path/to/model-qwen05/weights" },
    "qwen25": { "available": true, "weightsPath": "/path/to/model-qwen25/weights" }
  },
  "articleCount": 42,
  "summaryCount": 8
}
```

---

## Status Flow

```
POST /api/articles { url }
  → Article created, Summary created with status "pending"
  → Backend: extract body text, tokenize
  → Summary status → "running"
  → Backend: run RISC Zero host binary
  → Summary status → "completed" (with proof) or "failed"
```

Frontend polls `GET /api/summaries/:id` every few seconds while status is "pending" or "running".

---

## Error Format

All errors follow:
```json
{
  "error": "Human-readable error message"
}
```

HTTP status codes: 400 (bad request), 404 (not found), 409 (conflict), 500 (server error).

---

## CORS

Backend allows `http://localhost:3000` (Next.js dev server) via CORS headers.

---

## Notes for Frontend Dev

- The homepage should `GET /api/articles` and render the list
- Each article card shows: title, source, date, summary excerpt, proof badge (based on `summary.status`)
- Article detail page: `GET /api/articles/:id` for full text + summary + proof details
- "Submit URL" form: `POST /api/articles` with the URL
- Poll `GET /api/summaries/:id` while status is `pending` or `running` (5s interval)
- Proof details panel: show cycle count, execution time, receipt hash, image ID, dev-mode indicator
- The `devMode` flag means the proof was generated in RISC Zero dev mode (fast but no real ZK proof) — show as amber badge vs green
