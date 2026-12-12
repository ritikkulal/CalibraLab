export type DatasetId = 'churn' | 'fraud' | 'disease';

export type ModelId = 'logistic' | 'random_forest' | 'gbdt';

export type CalibrationMethodId = 'uncalibrated' | 'platt' | 'isotonic' | 'temperature';

export type BinningStrategy = 'uniform' | 'quantile';

export interface FeatureSpec {
  key: string;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  defaultValue: number;
  description: string;
}

export interface DatasetMetadata {
  id: DatasetId;
  name: string;
  domain: string;
  positiveLabel: string;
  negativeLabel: string;
  actionLabel: string;
  summary: string;
  defaultCostFP: number;
  defaultCostFN: number;
  costUnit: string;
  fpLabel: string;
  fnLabel: string;
  features: FeatureSpec[];
}

export interface DataSample {
  id: number;
  features: number[];
  label: 0 | 1;
  trueProb: number;
}

export interface DatasetSplits {
  metadata: DatasetMetadata;
  train: DataSample[];
  calibration: DataSample[];
  test: DataSample[];
  baseRate: number;
}

export interface ClassificationModel {
  id: ModelId;
  name: string;
  shortName: string;
  family: string;
  description: string;
  predictProbaSingle: (features: number[]) => number;
  predictProbaBatch: (samples: DataSample[]) => number[];
  trainDurationMs: number;
}

export interface Calibrator {
  id: CalibrationMethodId;
  name: string;
  shortName: string;
  summary: string;
  paramsDescription: string;
  transformSingle: (rawProb: number) => number;
  transformBatch: (rawProbs: number[]) => number[];
  transferCurve: Array<{ raw: number; calibrated: number }>;
}

export interface ReliabilityBin {
  index: number;
  lower: number;
  upper: number;
  midpoint: number;
  count: number;
  fraction: number;
  meanPredicted: number;
  empiricalPositiveRate: number;
  calibrationGap: number; // meanPredicted - empiricalPositiveRate (signed)
  absGap: number; // |meanPredicted - empiricalPositiveRate|
}

export interface BrierDecomposition {
  brierScore: number;
  reliability: number; // calibration error term (lower is better)
  resolution: number; // discrimination sharpness term (higher is better)
  uncertainty: number; // base rate variance p*(1-p)
}

export interface CalibrationMetrics {
  ece: number;
  mce: number;
  brierScore: number;
  brierDecomposition: BrierDecomposition;
  logLoss: number;
  rocAuc: number;
  meanPredictedProb: number;
  empiricalBaseRate: number;
  biasError: number; // meanPredictedProb - empiricalBaseRate
  bins: ReliabilityBin[];
  histogram: Array<{ lower: number; upper: number; count: number; fraction: number }>;
}

export interface CalibratedVariantResult {
  methodId: CalibrationMethodId;
  calibrator: Calibrator;
  testProbs: number[];
  metrics: CalibrationMetrics;
  eceReductionPct: number;
  brierReductionPct: number;
  logLossReductionPct: number;
}

export interface ModelExperimentResult {
  model: ClassificationModel;
  rawTestProbs: number[];
  rawCalProbs: number[];
  variants: Record<CalibrationMethodId, CalibratedVariantResult>;
  bestMethodByEce: CalibrationMethodId;
  bestMethodByBrier: CalibrationMethodId;
}

export interface ExperimentConfig {
  datasetId: DatasetId;
  sampleSize: number;
  seed: number;
  numBins: number;
  binningStrategy: BinningStrategy;
}

export interface ExperimentRunResult {
  config: ExperimentConfig;
  splits: DatasetSplits;
  models: Record<ModelId, ModelExperimentResult>;
  totalRuntimeMs: number;
  timestamp: string;
}

export interface DecisionOutcome {
  threshold: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  flaggedCount: number;
  flaggedRate: number;
  precision: number;
  recall: number;
  totalCost: number;
  avgCostPerCase: number;
  expectedCostAtScore: number;
}
