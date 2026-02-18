import type { Metadata } from "next";
import dynamic from "next/dynamic";
import Link from "next/link";
import { notFound } from "next/navigation";
import { getArticleById } from "@/lib/data";
import ProofBadge from "@/components/ProofBadge";

// bundle-dynamic-imports: ProofPanel is a client component with interactive
// state that's below the fold -- lazy-load to reduce initial JS bundle
const ProofPanel = dynamic(
  () => import("@/components/ProofPanel").then((m) => m.ProofPanel),
  { ssr: false }
);

type ArticleDetailParams = {
  params: Promise<{ id: string }>;
};

export async function generateMetadata({
  params,
}: ArticleDetailParams): Promise<Metadata> {
  const { id } = await params;
  const data = getArticleById(id);

  if (!data) {
    return { title: "Article Not Found" };
  }

  return {
    title: `${data.article.title} | Verifiable News`,
  };
}

function getProofStatus(
  data: ReturnType<typeof getArticleById>
): "verified" | "dev-mode" | "pending" {
  if (!data?.summary?.proof) {
    return "pending";
  }
  if (data.summary.proof.devMode) {
    return "dev-mode";
  }
  return "verified";
}

async function ArticleDetailPage({ params }: ArticleDetailParams) {
  const { id } = await params;
  const data = getArticleById(id);

  if (!data) {
    notFound();
  }

  const { article, summary } = data;
  const proofStatus = getProofStatus(data);
  const isVerified = proofStatus === "verified";

  return (
    <div className="max-w-3xl mx-auto px-6 sm:px-8 py-6 sm:py-8">
      {/* Back link */}
      <Link
        href="/"
        className="inline-flex items-center gap-1.5 text-sm text-zinc-500 dark:text-zinc-600 hover:text-zinc-800 dark:hover:text-zinc-300 transition-colors px-2 py-1.5 -ml-2 rounded-md hover:bg-surface-100 dark:hover:bg-surface-900"
      >
        <span aria-hidden="true">&larr;</span>
        Back
      </Link>

      {/* Article header */}
      <header className="mt-5 mb-6">
        <h1 className="text-3xl sm:text-4xl font-semibold text-zinc-900 dark:text-zinc-100 leading-tight tracking-tight text-balance">
          {article.title}
        </h1>

        <a
          href={article.sourceUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1.5 mt-5 text-sm text-sage-500 dark:text-sage-400 hover:text-sage-600 dark:hover:text-sage-500"
        >
          Read original article
          <span aria-hidden="true">&rarr;</span>
        </a>
      </header>

      {/* Summary section */}
      {summary ? (
        <div className="divide-y divide-zinc-200 dark:divide-zinc-800/30">
          <section className="pb-8">
            {/* Source + Date bar */}
            <div className="flex items-center gap-3 mb-4 text-xs text-zinc-500 dark:text-zinc-600">
              <span className="uppercase tracking-wider font-medium">
                {article.sourceName}
              </span>
              <span className="text-zinc-300 dark:text-zinc-700" aria-hidden="true">/</span>
              <time dateTime={article.publishDate}>
                {new Date(article.publishDate).toLocaleDateString("en-US", {
                  year: "numeric",
                  month: "long",
                  day: "numeric",
                })}
              </time>
            </div>

            <p className="text-lg sm:text-xl text-zinc-800 dark:text-zinc-200 leading-[1.4] whitespace-pre-line">
              {summary.summaryText}
            </p>

            {/* Model + Verified bar */}
            <div className="mt-6 flex items-center gap-3 text-xs text-zinc-500 dark:text-zinc-600">
              <a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct" target="_blank" rel="noopener noreferrer" className="font-mono text-zinc-500 dark:text-zinc-600 hover:text-sage-500 dark:hover:text-sage-400">{summary.modelName}</a>
              <span className="text-zinc-300 dark:text-zinc-700" aria-hidden="true">/</span>
              <ProofBadge status={proofStatus} />
            </div>
          </section>

          {/* Proof panel */}
          {summary.proof ? (
            <div className="py-8">
              <ProofPanel proof={summary.proof} />
            </div>
          ) : null}

          {/* What the proof guarantees */}
          {summary.proof ? (
            <section className="py-8 grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="bg-surface-100 dark:bg-surface-900 border border-zinc-200 dark:border-zinc-800/40 rounded-xl p-6">
                <h3 className="text-sm font-medium text-zinc-800 dark:text-zinc-200 mb-4 flex items-center gap-2">
                  <svg
                    className="size-4 text-sage-500 dark:text-sage-400" aria-hidden="true"
                    fill="none"
                    viewBox="0 0 24 24"
                    strokeWidth={2}
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
                    />
                  </svg>
                  Guaranteed
                </h3>
                <ul className="space-y-2.5 text-sm text-zinc-600 dark:text-zinc-400 leading-[1.4]">
                  <li className="flex items-start gap-2.5">
                    <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                    The claimed model was used to generate this summary
                  </li>
                  <li className="flex items-start gap-2.5">
                    <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                    The article text matches the committed input hash
                  </li>
                  <li className="flex items-start gap-2.5">
                    <span className="mt-1.5 size-1.5 rounded-full bg-sage-500 shrink-0" />
                    The summary is the unmodified output of the model
                  </li>
                </ul>
              </div>

              <div className="bg-surface-100 dark:bg-surface-900 border border-zinc-200 dark:border-zinc-800/40 rounded-xl p-6">
                <h3 className="text-sm font-medium text-zinc-800 dark:text-zinc-200 mb-4 flex items-center gap-2">
                  <svg
                    className="size-4 text-zinc-400 dark:text-zinc-500" aria-hidden="true"
                    fill="none"
                    viewBox="0 0 24 24"
                    strokeWidth={2}
                    stroke="currentColor"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z"
                    />
                  </svg>
                  Not guaranteed
                </h3>
                <ul className="space-y-2.5 text-sm text-zinc-600 dark:text-zinc-400 leading-[1.4]">
                  <li className="flex items-start gap-2.5">
                    <span className="mt-1.5 size-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600 shrink-0" />
                    Factual accuracy -- the model can hallucinate
                  </li>
                  <li className="flex items-start gap-2.5">
                    <span className="mt-1.5 size-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600 shrink-0" />
                    True unbiasedness -- bias is inherently subjective
                  </li>
                  <li className="flex items-start gap-2.5">
                    <span className="mt-1.5 size-1.5 rounded-full bg-zinc-400 dark:bg-zinc-600 shrink-0" />
                    Authenticity of the original article source
                  </li>
                </ul>
              </div>
            </section>
          ) : null}
        </div>
      ) : (
        <div className="py-10 text-center">
          <p className="text-zinc-500 dark:text-zinc-600">
            No summary has been generated for this article yet.
          </p>
        </div>
      )}
    </div>
  );
}

export default ArticleDetailPage;
