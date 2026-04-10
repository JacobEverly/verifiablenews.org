export type PredictionMarketClaimGroup = {
  proves: string[];
  doesNotProve: string[];
};

export type PredictionMarketStat = {
  label: string;
  value: string;
  detail: string;
};

export type PredictionMarketNarrativeCard = {
  title: string;
  body: string;
};

export type PredictionMarketLeadModel = {
  name: string;
  verdict: string;
  proofCost: string;
  stdin: string;
};

export type PredictionMarketEvidenceLift = {
  title: string;
  trackALabel: string;
  trackAValue: string;
  trackBLabel: string;
  trackBValue: string;
  body: string;
};

export type PredictionMarketLeaderboardRow = {
  name: string;
  proofCost: string;
  stdin: string;
  trackBBalancedAccuracy: string;
  falseYesRate: string;
  positioning: string;
};

export type PredictionMarketBenchmarkSection = {
  leadModel: PredictionMarketLeadModel;
  evidenceLift: PredictionMarketEvidenceLift;
  leaderboard: PredictionMarketLeaderboardRow[];
  methodology: string[];
};

export type PredictionMarketCase = {
  question: string;
  marketType: string;
  status: "correct" | "miss";
  actualOutcome: "YES" | "NO";
  modelOutcome: "YES" | "NO";
  volumeUsd: number;
  ruleSummary: string;
  evidence: string;
  takeaway: string;
};

export type PredictionMarketWorkflowStep = {
  title: string;
  body: string;
};

export type PredictionMarketPilot = {
  summary: string;
  scope: string[];
  integrationPoints: string[];
  samplePayload: string;
};

export type PredictionMarketDemoData = {
  hero: {
    eyebrow: string;
    title: string;
    subtitle: string;
  };
  stats: PredictionMarketStat[];
  claims: PredictionMarketClaimGroup;
  whyNow: PredictionMarketNarrativeCard[];
  benchmarks: PredictionMarketBenchmarkSection;
  cases: PredictionMarketCase[];
  workflow: PredictionMarketWorkflowStep[];
  pilot: PredictionMarketPilot;
};
