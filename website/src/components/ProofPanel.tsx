import { ProofDetails } from "@/types";

type ProofPanelProps = {
  proof: ProofDetails;
};

// rendering-hoist-jsx: static SVGs hoisted outside component
const shieldIcon = (
  <svg
    className="size-4 text-sage-500 dark:text-sage-400"
    fill="none"
    viewBox="0 0 24 24"
    strokeWidth={2}
    stroke="currentColor"
    aria-hidden="true"
  >
    <path
      strokeLinecap="round"
      strokeLinejoin="round"
      d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"
    />
  </svg>
);

export function ProofPanel({ proof }: ProofPanelProps) {
  return (
    <div className="bg-surface-100 dark:bg-surface-900 border border-zinc-200 dark:border-zinc-800/50 rounded-xl overflow-hidden">
      <div className="flex items-center gap-2.5 px-6 py-4">
        {shieldIcon}
        <span className="text-sm font-medium text-zinc-800 dark:text-zinc-200">
          Proof Details
        </span>
      </div>

      <div className="px-6 pb-6 space-y-5">
        {proof.devMode ? (
          <div className="bg-amber-500/5 border border-amber-500/15 rounded-lg px-4 py-3">
            <p className="text-sm text-amber-600 dark:text-amber-400">
              Dev Mode -- proof was generated without cryptographic
              verification
            </p>
          </div>
        ) : null}

        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          <MetricCard
            label="Cycles"
            value={formatCycles(proof.cycleCount)}
          />
          <MetricCard
            label="Execution"
            value={formatTime(proof.executionTimeSeconds)}
          />
          <MetricCard
            label="Segments"
            value={
              proof.segments > 0
                ? proof.segments.toLocaleString()
                : "N/A"
            }
          />
          <MetricCard
            label="Est. Cost"
            value={formatCost(proof.cycleCount)}
          />
        </div>

        {!proof.devMode ? (
          <div className="bg-sage-500/5 border border-sage-500/10 rounded-lg px-4 py-3">
            <p className="text-xs text-sage-600 dark:text-sage-400 font-medium mb-1">
              Security Level
            </p>
            <p className="text-sm text-zinc-600 dark:text-zinc-400">
              Freivalds verification with ~2<sup>-31</sup> soundness error
              -- STARK proof over RISC-V execution trace
            </p>
          </div>
        ) : null}

        <div className="space-y-2.5">
          <p className="text-xs text-zinc-500 dark:text-zinc-600 font-medium uppercase tracking-wider">
            Cryptographic Hashes
          </p>
          <div className="space-y-1.5">
            <HashRow label="Receipt" value={proof.receiptHash} />
            <HashRow label="Input" value={proof.inputHash} />
            <HashRow label="Image ID" value={proof.imageId} />
            <HashRow label="Journal" value={proof.journalHash} />
          </div>
        </div>
      </div>
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-surface-50 dark:bg-surface-850 border border-zinc-200 dark:border-transparent rounded-lg p-4">
      <p className="text-lg font-semibold text-sage-500 dark:text-sage-400 font-mono tabular-nums">
        {value}
      </p>
      <p className="text-xs text-zinc-500 dark:text-zinc-600 mt-1">{label}</p>
    </div>
  );
}

function HashRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center gap-3 min-w-0">
      <span className="text-xs text-zinc-500 dark:text-zinc-600 w-16 shrink-0">{label}</span>
      <code className="text-xs text-zinc-600 dark:text-zinc-500 font-mono truncate min-w-0">
        {value}
      </code>
    </div>
  );
}

function formatCycles(cycles: number): string {
  if (cycles >= 1_000_000_000_000) {
    return `${(cycles / 1_000_000_000_000).toFixed(1)}T`;
  }
  if (cycles >= 1_000_000_000) {
    return `${(cycles / 1_000_000_000).toFixed(1)}B`;
  }
  if (cycles >= 1_000_000) {
    return `${(cycles / 1_000_000).toFixed(1)}M`;
  }
  return cycles.toLocaleString();
}

function formatTime(seconds: number): string {
  if (seconds < 60) {
    return `${seconds.toFixed(1)}s`;
  }
  const mins = Math.floor(seconds / 60);
  const secs = Math.round(seconds % 60);
  return `${mins}m ${secs}s`;
}

function formatCost(cycles: number): string {
  const cost = (cycles / 1_000_000_000) * 0.00007;
  if (cost < 0.01) {
    return `<$0.01`;
  }
  return `$${cost.toFixed(2)}`;
}
