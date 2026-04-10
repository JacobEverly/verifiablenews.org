import type { PredictionMarketStat } from "@/types/prediction-markets";

export function StatCard({ stat }: { stat: PredictionMarketStat }) {
  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
      <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
        {stat.label}
      </p>
      <p className="mt-2 text-3xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        {stat.value}
      </p>
      <p className="mt-2 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
        {stat.detail}
      </p>
    </div>
  );
}
