import type { PredictionMarketDemoData } from "@/types/prediction-markets";

let predictionMarketDemo: PredictionMarketDemoData | null = null;

try {
  predictionMarketDemo = require("../../data/prediction-market-demo.json") as PredictionMarketDemoData;
} catch {
  console.warn("No prediction-market-demo.json found");
}

export function getPredictionMarketDemo(): PredictionMarketDemoData {
  if (!predictionMarketDemo) {
    throw new Error("prediction market demo data is missing");
  }

  return predictionMarketDemo;
}
