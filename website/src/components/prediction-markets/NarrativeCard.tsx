import type { PredictionMarketNarrativeCard } from "@/types/prediction-markets";

export function NarrativeCard({
  card,
}: {
  card: PredictionMarketNarrativeCard;
}) {
  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
      <h3 className="text-lg font-semibold text-zinc-900 dark:text-zinc-100">
        {card.title}
      </h3>
      <p className="mt-3 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
        {card.body}
      </p>
    </div>
  );
}
