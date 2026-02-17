export interface VerifiedSummary {
  id: string;
  originalTitle: string;
  sourceName: string;
  sourceUrl: string;
  publishDate: string;
  summaryText: string;
  modelName: string;
  verificationStatus: "verified" | "dev-mode" | "pending";
  proofTimestamp: string;
  cycleCount: number;
  executionTimeSeconds: number;
  proofReceiptHash: string;
  inputHash: string;
}
