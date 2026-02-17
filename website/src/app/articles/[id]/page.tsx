import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { getArticleById } from "@/lib/data";
import ProofBadge from "@/components/ProofBadge";
import { ProofPanel } from "@/components/ProofPanel";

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
    title: `${data.article.title} — Boundless`,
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
  const borderColor = isVerified ? "border-green-600" : "border-amber-500";

  return (
    <main className="max-w-3xl mx-auto px-4 sm:px-6 lg:px-8 py-12">
      {/* Back link */}
      <Link
        href="/"
        className="inline-flex items-center gap-1 text-sm text-zinc-500 hover:text-zinc-300 transition-colors"
      >
        <span aria-hidden="true">&larr;</span>
        Back
      </Link>

      {/* Article header */}
      <header className="mt-8 mb-10">
        <div className="flex items-center gap-3 text-sm text-zinc-500 mb-4">
          <span>{article.sourceName}</span>
          <span className="text-zinc-700">&middot;</span>
          <time dateTime={article.publishDate}>
            {new Date(article.publishDate).toLocaleDateString("en-US", {
              year: "numeric",
              month: "long",
              day: "numeric",
            })}
          </time>
          <ProofBadge status={proofStatus} />
        </div>

        <h1 className="text-3xl sm:text-4xl font-bold text-zinc-100 leading-tight tracking-tight">
          {article.title}
        </h1>

        <a
          href={article.sourceUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 mt-4 text-sm font-medium text-green-500 hover:text-green-400 transition-colors"
        >
          Read original article
          <span aria-hidden="true">&rarr;</span>
        </a>
      </header>

      {/* Summary section */}
      {summary ? (
        <div className="space-y-8">
          <section
            className={`bg-zinc-900/60 border border-zinc-800 rounded-xl p-6 sm:p-8 border-l-4 ${borderColor}`}
          >
            <div className="text-[11px] text-zinc-500 uppercase tracking-widest font-semibold mb-4">
              AI-Generated Summary
            </div>

            <p className="text-base sm:text-lg text-zinc-200 leading-7 sm:leading-8 whitespace-pre-line">
              {summary.summaryText}
            </p>

            <div className="mt-6 pt-4 border-t border-zinc-800 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-zinc-500">
              <span>Model: {summary.modelName}</span>
              {summary.completedAt && (
                <>
                  <span className="text-zinc-700">&middot;</span>
                  <span>
                    Completed{" "}
                    {new Date(summary.completedAt).toLocaleDateString("en-US", {
                      year: "numeric",
                      month: "short",
                      day: "numeric",
                    })}
                  </span>
                </>
              )}
            </div>
          </section>

          {/* Proof panel */}
          {summary.proof && <ProofPanel proof={summary.proof} />}

          {/* What the proof guarantees */}
          {summary.proof && (
            <section className="grid grid-cols-1 sm:grid-cols-2 gap-6">
              <div className="bg-zinc-900/40 border border-zinc-800 rounded-xl p-5 sm:p-6">
                <h3 className="text-sm font-semibold text-zinc-200 mb-3 flex items-center gap-2">
                  <svg
                    className="size-4 text-green-500"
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
                  What this proof guarantees
                </h3>
                <ul className="space-y-2 text-sm text-zinc-400 leading-relaxed">
                  <li className="flex items-start gap-2">
                    <span className="mt-1.5 size-1.5 rounded-full bg-green-600 shrink-0" />
                    The claimed model was used to generate this summary
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="mt-1.5 size-1.5 rounded-full bg-green-600 shrink-0" />
                    The article text matches the committed input hash
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="mt-1.5 size-1.5 rounded-full bg-green-600 shrink-0" />
                    The summary is the unmodified output of the model
                  </li>
                </ul>
              </div>

              <div className="bg-zinc-900/40 border border-zinc-800 rounded-xl p-5 sm:p-6">
                <h3 className="text-sm font-semibold text-zinc-200 mb-3 flex items-center gap-2">
                  <svg
                    className="size-4 text-zinc-500"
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
                  What it does NOT guarantee
                </h3>
                <ul className="space-y-2 text-sm text-zinc-400 leading-relaxed">
                  <li className="flex items-start gap-2">
                    <span className="mt-1.5 size-1.5 rounded-full bg-zinc-600 shrink-0" />
                    Factual accuracy -- the model can hallucinate
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="mt-1.5 size-1.5 rounded-full bg-zinc-600 shrink-0" />
                    True unbiasedness -- bias is inherently subjective
                  </li>
                  <li className="flex items-start gap-2">
                    <span className="mt-1.5 size-1.5 rounded-full bg-zinc-600 shrink-0" />
                    Authenticity of the original article source
                  </li>
                </ul>
              </div>
            </section>
          )}
        </div>
      ) : (
        <div className="bg-zinc-900/60 border border-zinc-800 rounded-xl p-8 text-center">
          <p className="text-zinc-400">
            No summary has been generated for this article yet.
          </p>
        </div>
      )}
    </main>
  );
}

export default ArticleDetailPage;
