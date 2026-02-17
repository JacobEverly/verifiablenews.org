"use client";

import { useState } from "react";
import { ProofDetails } from "@/types";

type ProofPanelProps = {
  proof: ProofDetails;
};

export function ProofPanel({ proof }: ProofPanelProps) {
  const [expanded, setExpanded] = useState(true);

  return (
    <div className="bg-zinc-900 border border-zinc-800 rounded-xl overflow-hidden">
      <button
        onClick={() => setExpanded(!expanded)}
        className="w-full flex items-center justify-between p-4 text-left hover:bg-zinc-800/50 transition-colors"
      >
        <div className="flex items-center gap-2">
          <svg
            className="size-5 text-green-500"
            fill="none"
            viewBox="0 0 24 24"
            strokeWidth={2}
            stroke="currentColor"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              d="M9 12.75L11.25 15 15 9.75m-3-7.036A11.959 11.959 0 013.598 6 11.99 11.99 0 003 9.749c0 5.592 3.824 10.29 9 11.623 5.176-1.332 9-6.03 9-11.622 0-1.31-.21-2.571-.598-3.751h-.152c-3.196 0-6.1-1.248-8.25-3.285z"
            />
          </svg>
          <span className="text-sm font-semibold text-zinc-100">
            Proof Verification Details
          </span>
        </div>
        <svg
          className={`size-4 text-zinc-400 transition-transform ${
            expanded ? "rotate-180" : ""
          }`}
          fill="none"
          viewBox="0 0 24 24"
          strokeWidth={2}
          stroke="currentColor"
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d="M19.5 8.25l-7.5 7.5-7.5-7.5"
          />
        </svg>
      </button>

      {expanded && (
        <div className="px-4 pb-4 space-y-4">
          {proof.devMode && (
            <div className="bg-amber-500/10 border border-amber-500/25 rounded-lg p-3">
              <div className="flex items-center gap-2">
                <svg
                  className="size-4 text-amber-400"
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
                <span className="text-sm text-amber-400 font-medium">
                  Dev Mode — proof was generated without cryptographic verification
                </span>
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <MetricCard
              label="Cycles"
              value={formatCycles(proof.cycleCount)}
            />
            <MetricCard
              label="Execution Time"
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

          {!proof.devMode && (
            <div className="bg-green-600/5 border border-green-600/15 rounded-lg p-3">
              <div className="text-xs text-green-500 font-medium mb-1">
                Security Level
              </div>
              <div className="text-sm text-zinc-300">
                Freivalds verification with ~2<sup>-31</sup> soundness error
                — STARK proof over RISC-V execution trace
              </div>
            </div>
          )}

          <div className="space-y-2">
            <div className="text-xs text-zinc-500 font-medium uppercase tracking-wider">
              Cryptographic Hashes
            </div>
            <HashRow label="Receipt Hash" value={proof.receiptHash} />
            <HashRow label="Input Hash" value={proof.inputHash} />
            <HashRow label="Image ID" value={proof.imageId} />
            <HashRow label="Journal Hash" value={proof.journalHash} />
          </div>
        </div>
      )}
    </div>
  );
}

function MetricCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-zinc-800/50 rounded-lg p-3">
      <div className="text-lg font-bold text-green-500">{value}</div>
      <div className="text-xs text-zinc-500 mt-0.5">{label}</div>
    </div>
  );
}

function HashRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col sm:flex-row sm:items-center gap-1 sm:gap-3">
      <span className="text-xs text-zinc-500 sm:w-28 shrink-0">{label}</span>
      <code className="text-xs text-zinc-400 font-mono truncate">{value}</code>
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
