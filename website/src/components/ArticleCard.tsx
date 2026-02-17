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
    <Link href={`/articles/${a.id}`} className="group block">
      <article className="px-5 py-5 rounded-lg bg-zinc-950 hover:bg-zinc-900/60 transition-colors border border-transparent hover:border-zinc-800/60">
        {/* Source + Date */}
        <div className="flex items-center gap-2 mb-2.5">
          <span className="text-xs font-medium text-zinc-500">
            {a.sourceName}
          </span>
          <span className="text-zinc-700 text-xs" aria-hidden="true">
            /
          </span>
          <time
            dateTime={a.publishDate}
            className="text-xs text-zinc-600"
          >
            {formattedDate}
          </time>
        </div>

        {/* Headline */}
        <h3 className="text-zinc-100 font-semibold text-lg sm:text-xl leading-snug mb-2.5 group-hover:text-white transition-colors">
          {a.title}
        </h3>

        {/* Summary */}
        {s?.summaryText && (
          <p className="text-zinc-400 text-sm leading-relaxed mb-4 line-clamp-4">
            {s.summaryText}
          </p>
        )}

        {/* Bottom row: Proof badge + Model */}
        <div className="flex items-center justify-between pt-3 border-t border-zinc-800/50">
          <ProofBadge status={badgeStatus} />
          {s && (
            <span className="text-xs text-zinc-600 font-mono">
              {s.modelName}
            </span>
          )}
        </div>
      </article>
    </Link>
  );
}
