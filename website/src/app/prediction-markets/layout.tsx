import type { Metadata } from "next";
import { SmoothScroll } from "@/components/providers/SmoothScroll";

export const metadata: Metadata = {
  title: "Prediction Market Settlement Demo — Boundless",
  description:
    "A benchmark-backed demo showing the credible V1 path to verifiable prediction-market settlement with ZK-proved model execution.",
  openGraph: {
    title: "Prediction Market Settlement Demo — Boundless",
    description:
      "Evidence-backed retrospective performance on real resolved markets. A constrained V1 path to verifiable settlement.",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "Prediction Market Settlement Demo — Boundless",
    description:
      "Evidence-backed retrospective performance on real resolved markets.",
  },
};

export default function PredictionMarketsLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return <SmoothScroll>{children}</SmoothScroll>;
}
