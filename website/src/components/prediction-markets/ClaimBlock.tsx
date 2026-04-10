export function ClaimBlock({
  title,
  items,
  positive = false,
}: {
  title: string;
  items: string[];
  positive?: boolean;
}) {
  return (
    <div
      className={`rounded-2xl border p-5 ${
        positive
          ? "border-sage-200 dark:border-sage-800/40 bg-sage-50/70 dark:bg-sage-900/15"
          : "border-zinc-200 dark:border-zinc-800/50 bg-white dark:bg-surface-900"
      }`}
    >
      <p className="text-sm font-medium text-zinc-900 dark:text-zinc-100">
        {title}
      </p>
      <ul className="mt-3 space-y-2 text-sm leading-relaxed text-zinc-600 dark:text-zinc-400">
        {items.map((item) => (
          <li key={item} className="flex gap-2">
            <span
              className={`mt-2 size-1.5 shrink-0 rounded-full ${
                positive ? "bg-sage-500" : "bg-zinc-400 dark:bg-zinc-600"
              }`}
            />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </div>
  );
}
