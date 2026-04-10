import type { PredictionMarketCase } from "@/types/prediction-markets";
import { formatUsd } from "./utils";

function VerdictBox({
  label,
  value,
  tone = "neutral",
}: {
  label: string;
  value: "YES" | "NO";
  tone?: "neutral" | "positive" | "negative";
}) {
  const toneClass =
    tone === "positive"
      ? "border-sage-200 dark:border-sage-800/40 bg-sage-50/70 dark:bg-sage-900/15"
      : tone === "negative"
        ? "border-red-200 dark:border-red-800/40 bg-red-50/70 dark:bg-red-900/15"
        : "border-zinc-200 dark:border-zinc-800/50 bg-surface-50 dark:bg-surface-950";

  return (
    <div className={`rounded-xl border px-4 py-3 ${toneClass}`}>
      <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
        {label}
      </p>
      <p className="mt-1 text-xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        {value}
      </p>
    </div>
  );
}

export function MarketCaseCard({ market }: { market: PredictionMarketCase }) {
  const isCorrect = market.status === "correct";

  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
      <div className="flex flex-wrap items-center gap-2">
        <span
          className={`inline-flex items-center rounded-full px-2.5 py-1 text-[11px] uppercase tracking-[0.14em] ${
            isCorrect
              ? "bg-sage-100 text-sage-700 dark:bg-sage-900/30 dark:text-sage-300"
              : "bg-red-100 text-red-700 dark:bg-red-900/30 dark:text-red-300"
          }`}
        >
          {isCorrect ? "Matched outcome" : "Missed market"}
        </span>
        <span className="inline-flex items-center rounded-full bg-surface-100 px-2.5 py-1 text-[11px] uppercase tracking-[0.14em] text-zinc-600 dark:bg-surface-950 dark:text-zinc-400">
          {market.marketType}
        </span>
        <span className="ml-auto text-sm text-zinc-500 dark:text-zinc-500">
          {formatUsd(market.volumeUsd)}
        </span>
      </div>

      <h3 className="mt-4 text-xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        {market.question}
      </h3>

      <div className="mt-4 grid gap-3 sm:grid-cols-2">
        <VerdictBox label="Actual outcome" value={market.actualOutcome} />
        <VerdictBox
          label="Model outcome"
          value={market.modelOutcome}
          tone={isCorrect ? "positive" : "negative"}
        />
      </div>

      <details className="mt-4 rounded-xl border border-zinc-200 dark:border-zinc-800/50 bg-surface-50 dark:bg-surface-950 px-4 py-3">
        <summary className="cursor-pointer text-sm font-medium text-zinc-900 dark:text-zinc-100">
          Show rule summary and evidence
        </summary>
        <div className="mt-3 space-y-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
          <div>
            <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
              Rule summary
            </p>
            <p className="mt-1">{market.ruleSummary}</p>
          </div>
          <div>
            <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
              Recorded evidence
            </p>
            <p className="mt-1">{market.evidence}</p>
          </div>
        </div>
      </details>

      <p className="mt-4 text-sm leading-relaxed text-zinc-700 dark:text-zinc-300">
        {market.takeaway}
      </p>
    </div>
  );
}
