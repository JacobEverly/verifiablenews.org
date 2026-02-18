"use client";

import { useState, useRef, useEffect, useCallback } from "react";

// Hoisted static SVGs -- avoid recreating on every render (rendering-hoist-jsx)
const verifiedIcon = (
  <svg
    className="w-3.5 h-3.5"
    fill="none"
    viewBox="0 0 24 24"
    strokeWidth={2.5}
    stroke="currentColor"
    aria-hidden="true"
  >
    <path
      strokeLinecap="round"
      strokeLinejoin="round"
      d="M9 12.75L11.25 15 15 9.75M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
    />
  </svg>
);

const devModeIcon = (
  <svg
    className="w-3.5 h-3.5"
    fill="none"
    viewBox="0 0 24 24"
    strokeWidth={2.5}
    stroke="currentColor"
    aria-hidden="true"
  >
    <path
      strokeLinecap="round"
      strokeLinejoin="round"
      d="M11.42 15.17l-5.59-3.43a.75.75 0 01.25-1.38l14.5-2a.75.75 0 01.83 1.05l-5.59 9.42a.75.75 0 01-1.4-.05l-3-7.61z"
    />
  </svg>
);

const pendingIcon = (
  <svg
    className="w-3.5 h-3.5 animate-spin motion-reduce:animate-none"
    fill="none"
    viewBox="0 0 24 24"
    aria-hidden="true"
  >
    <circle
      className="opacity-25"
      cx="12"
      cy="12"
      r="10"
      stroke="currentColor"
      strokeWidth="4"
    />
    <path
      className="opacity-75"
      fill="currentColor"
      d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
    />
  </svg>
);

const tooltips: Record<string, string> = {
  verified:
    "This summary was generated inside a RISC Zero zkVM and a cryptographic proof (zk-STARK) was verified, guaranteeing the output was produced by the exact AI model claimed, without tampering.",
  "dev-mode":
    "This summary was generated with RISC Zero dev mode enabled. Proof generation was skipped for faster processing. The output is not cryptographically verified.",
  pending:
    "A cryptographic proof is being generated for this summary. Once complete, it will be independently verifiable.",
};

function Tooltip({
  text,
  anchorRef,
  visible,
}: {
  text: string;
  anchorRef: React.RefObject<HTMLElement | null>;
  visible: boolean;
}) {
  const tooltipRef = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState<"bottom" | "top">("bottom");

  useEffect(() => {
    if (!visible || !anchorRef.current || !tooltipRef.current) return;
    const anchorRect = anchorRef.current.getBoundingClientRect();
    const tooltipRect = tooltipRef.current.getBoundingClientRect();
    const spaceBelow = window.innerHeight - anchorRect.bottom;
    setPosition(spaceBelow < tooltipRect.height + 12 ? "top" : "bottom");
  }, [visible, anchorRef]);

  if (!visible) return null;

  const posClass =
    position === "bottom" ? "top-full mt-2" : "bottom-full mb-2";

  return (
    <div
      ref={tooltipRef}
      role="tooltip"
      className={`absolute right-0 ${posClass} z-50 w-56 px-3 py-2 text-xs leading-relaxed rounded-lg shadow-lg bg-zinc-800 text-zinc-100 dark:bg-zinc-100 dark:text-zinc-800 pointer-events-none`}
    >
      {text}
    </div>
  );
}

interface ProofBadgeProps {
  status: "verified" | "dev-mode" | "pending";
}

export default function ProofBadge({ status }: ProofBadgeProps) {
  const [showTooltip, setShowTooltip] = useState(false);
  const helpRef = useRef<HTMLButtonElement>(null);

  const open = useCallback(() => setShowTooltip(true), []);
  const close = useCallback(() => setShowTooltip(false), []);

  const badgeClasses: Record<string, string> = {
    verified:
      "bg-sage-500/10 text-sage-600 dark:text-sage-400 border-sage-500/20 hover:shadow-[0_0_8px_rgba(141,168,110,0.35)]",
    "dev-mode":
      "bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/20 hover:shadow-[0_0_8px_rgba(245,158,11,0.35)]",
    pending: "bg-zinc-500/10 text-zinc-500 border-zinc-500/20",
  };

  const icons: Record<string, React.ReactNode> = {
    verified: verifiedIcon,
    "dev-mode": devModeIcon,
    pending: pendingIcon,
  };

  const labels: Record<string, string> = {
    verified: "Verified",
    "dev-mode": "Dev Mode",
    pending: "Pending",
  };

  return (
    <button
      ref={helpRef}
      type="button"
      className={`relative inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium border cursor-help transition-shadow duration-200 ${badgeClasses[status]}`}
      onMouseEnter={open}
      onMouseLeave={close}
      onFocus={open}
      onBlur={close}
      aria-label={tooltips[status]}
    >
      {icons[status]}
      {labels[status]}
      <Tooltip
        text={tooltips[status]}
        anchorRef={helpRef}
        visible={showTooltip}
      />
    </button>
  );
}
