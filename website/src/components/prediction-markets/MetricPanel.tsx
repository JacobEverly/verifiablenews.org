export function MetricPanel({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone: "muted" | "positive";
}) {
  const toneClass =
    tone === "positive"
      ? "border-sage-200 dark:border-sage-800/40 bg-sage-50/70 dark:bg-sage-900/15"
      : "border-zinc-200 dark:border-zinc-800/50 bg-surface-50 dark:bg-surface-950";

  return (
    <div className={`rounded-xl border px-4 py-4 ${toneClass}`}>
      <p className="text-[11px] uppercase tracking-[0.16em] text-zinc-500 dark:text-zinc-500">
        {label}
      </p>
      <p className="mt-2 text-3xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-100">
        {value}
      </p>
    </div>
  );
}
