import Link from "next/link";
import { ArticleWithSummary } from "@/types";
import ProofBadge from "./ProofBadge";

type ArticleCardProps = {
  article: ArticleWithSummary;
};

export function ArticleCard({ article }: ArticleCardProps) {
  const { article: a, summary: s } = article;
  const badgeStatus = s?.proof?.devMode
    ? "dev-mode"
    : s?.proof
      ? "verified"
      : "pending";

  const formattedDate = new Date(a.publishDate).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });

  return (
    <Link href={`/articles/${a.id}`} className="group block -mx-4 px-4 rounded-lg transition-colors duration-200 hover:bg-surface-100/60 dark:hover:bg-surface-900/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sage-400 focus-visible:rounded-lg">
      <article className="py-8">
        {/* Source + Date */}
        <div className="flex items-center gap-3 mb-4">
          <span className="text-xs font-medium text-zinc-500 tracking-wider uppercase">
            {a.sourceName}
          </span>
          <span className="text-zinc-300 dark:text-zinc-700 text-xs" aria-hidden="true">
            /
          </span>
          <time dateTime={a.publishDate} className="text-xs text-zinc-500 dark:text-zinc-600">
            {formattedDate}
          </time>
        </div>

        {/* Headline */}
        <h3 className="text-zinc-900 dark:text-zinc-100 font-semibold text-2xl sm:text-3xl leading-tight mb-4 group-hover:text-sage-500 dark:group-hover:text-sage-400 transition-colors duration-200 tracking-tight">
          {a.title}
        </h3>

        {/* Summary */}
        {s?.summaryText ? (
          <p className="text-zinc-600 dark:text-zinc-400 text-base sm:text-lg leading-[1.4] mb-4 line-clamp-3">
            {s.summaryText}
          </p>
        ) : null}

        {/* Model + Verified bar */}
        {s ? (
          <div className="flex items-center gap-3">
            <span className="text-xs font-medium text-zinc-500 font-mono">
              {s.modelName}
            </span>
            <span className="text-zinc-300 dark:text-zinc-700 text-xs" aria-hidden="true">
              /
            </span>
            <ProofBadge status={badgeStatus} />
          </div>
        ) : null}
      </article>
    </Link>
  );
}
