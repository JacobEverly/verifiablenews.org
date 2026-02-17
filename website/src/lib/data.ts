import { ArticleWithSummary } from "@/types";
import articlesData from "../../data/articles.json";

const articles: ArticleWithSummary[] = articlesData as ArticleWithSummary[];

export function getArticles(limit?: number, offset = 0): ArticleWithSummary[] {
  const sorted = [...articles].sort(
    (a, b) =>
      new Date(b.article.publishDate).getTime() -
      new Date(a.article.publishDate).getTime()
  );
  if (limit) {
    return sorted.slice(offset, offset + limit);
  }
  return sorted.slice(offset);
}

export function getArticleById(id: string): ArticleWithSummary | undefined {
  return articles.find((a) => a.article.id === id);
}

export type Stats = {
  articleCount: number;
  verifiedCount: number;
  totalCycles: number;
  estimatedCost: number;
  modelName: string;
};

export function getStats(): Stats {
  const verified = articles.filter(
    (a) => a.summary?.proof && !a.summary.proof.devMode
  );
  const totalCycles = verified.reduce(
    (sum, a) => sum + (a.summary?.proof?.cycleCount ?? 0),
    0
  );
  // Estimate: ~$0.00007 per billion cycles (Boundless network pricing estimate)
  const estimatedCost = (totalCycles / 1_000_000_000) * 0.00007;

  return {
    articleCount: articles.length,
    verifiedCount: verified.length,
    totalCycles,
    estimatedCost,
    modelName: "Qwen2.5-0.5B",
  };
}
