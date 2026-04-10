import type { PredictionMarketWorkflowStep } from "@/types/prediction-markets";

export function WorkflowCard({
  index,
  step,
}: {
  index: number;
  step: PredictionMarketWorkflowStep;
}) {
  return (
    <div className="rounded-2xl border border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900 p-5">
      <div className="flex items-center gap-3">
        <span className="flex size-8 items-center justify-center rounded-full bg-sage-100 text-sm font-semibold text-sage-700 dark:bg-sage-900/30 dark:text-sage-300">
          {index}
        </span>
        <h3 className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
          {step.title}
        </h3>
      </div>
      <p className="mt-4 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
        {step.body}
      </p>
    </div>
  );
}
