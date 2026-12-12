import { fitAllCalibrators } from './calibration';
import { generateStratifiedDataset } from './datasets';
import { evaluateCalibration } from './metrics';
import {
  trainGradientBoostedTrees,
  trainLogisticRegression,
  trainRandomForest,
} from './models';
import {
  CalibratedVariantResult,
  CalibrationMethodId,
  ClassificationModel,
  ExperimentConfig,
  ExperimentRunResult,
  ModelExperimentResult,
  ModelId,
} from './types';

export const MODEL_ORDER: ModelId[] = ['logistic', 'random_forest', 'gbdt'];

export const CALIBRATION_ORDER: CalibrationMethodId[] = [
  'uncalibrated',
  'platt',
  'isotonic',
  'temperature',
];

function pctImprovement(baseline: number, current: number): number {
  if (baseline <= 1e-9) return 0;
  return ((baseline - current) / baseline) * 100;
}

/**
 * Executes the complete training, calibration, and out-of-sample evaluation pipeline:
 * 1. Generate stratified 60% train / 20% calibration / 20% test splits
 * 2. Train Logistic Regression, Random Forest, and Gradient Boosted Trees on train split
 * 3. Fit Platt, Isotonic (PAVA), and Temperature calibrators strictly on calibration split
 * 4. Evaluate all uncalibrated and calibrated probabilities on unseen test split
 */
export function runCalibrationExperiment(config: ExperimentConfig): ExperimentRunResult {
  const tStart = performance.now();
  const splits = generateStratifiedDataset(config.datasetId, config.sampleSize, config.seed);

  const calLabels = splits.calibration.map((s) => s.label);
  const testLabels = splits.test.map((s) => s.label);

  const trainedModels: Record<ModelId, ClassificationModel> = {
    logistic: trainLogisticRegression(splits.train),
    random_forest: trainRandomForest(splits.train, config.seed),
    gbdt: trainGradientBoostedTrees(splits.train),
  };

  const models = {} as Record<ModelId, ModelExperimentResult>;

  for (const modelId of MODEL_ORDER) {
    const model = trainedModels[modelId];
    const rawCalProbs = model.predictProbaBatch(splits.calibration);
    const rawTestProbs = model.predictProbaBatch(splits.test);

    const calibrators = fitAllCalibrators(rawCalProbs, calLabels);
    const rawMetrics = evaluateCalibration(
      rawTestProbs,
      testLabels,
      config.numBins,
      config.binningStrategy
    );

    const variants = {} as Record<CalibrationMethodId, CalibratedVariantResult>;

    for (const methodId of CALIBRATION_ORDER) {
      const calibrator = calibrators[methodId];
      const testProbs =
        methodId === 'uncalibrated' ? rawTestProbs : calibrator.transformBatch(rawTestProbs);
      const metrics =
        methodId === 'uncalibrated'
          ? rawMetrics
          : evaluateCalibration(testProbs, testLabels, config.numBins, config.binningStrategy);

      variants[methodId] = {
        methodId,
        calibrator,
        testProbs,
        metrics,
        eceReductionPct: pctImprovement(rawMetrics.ece, metrics.ece),
        brierReductionPct: pctImprovement(rawMetrics.brierScore, metrics.brierScore),
        logLossReductionPct: pctImprovement(rawMetrics.logLoss, metrics.logLoss),
      };
    }

    let bestMethodByEce: CalibrationMethodId = 'uncalibrated';
    let bestMethodByBrier: CalibrationMethodId = 'uncalibrated';
    for (const methodId of CALIBRATION_ORDER) {
      if (variants[methodId].metrics.ece < variants[bestMethodByEce].metrics.ece) {
        bestMethodByEce = methodId;
      }
      if (variants[methodId].metrics.brierScore < variants[bestMethodByBrier].metrics.brierScore) {
        bestMethodByBrier = methodId;
      }
    }

    models[modelId] = {
      model,
      rawTestProbs,
      rawCalProbs,
      variants,
      bestMethodByEce,
      bestMethodByBrier,
    };
  }

  return {
    config,
    splits,
    models,
    totalRuntimeMs: performance.now() - tStart,
    timestamp: new Date().toISOString(),
  };
}

/**
 * Generates a structured Markdown technical report populated with the live experiment metrics.
 */
export function buildMarkdownReport(run: ExperimentRunResult): string {
  const { splits, config, models } = run;
  const lines: string[] = [];

  lines.push(`# Probability Calibration Report — ${splits.metadata.name}`);
  lines.push('');
  lines.push(`- **Domain:** ${splits.metadata.domain}`);
  lines.push(
    `- **Dataset Split:** ${config.sampleSize.toLocaleString()} total samples (${splits.train.length} train / ${splits.calibration.length} calibration / ${splits.test.length} test, stratified)`
  );
  lines.push(`- **Empirical Positive Rate:** ${(splits.baseRate * 100).toFixed(2)}%`);
  lines.push(
    `- **Reliability Evaluation:** ${config.numBins} ${config.binningStrategy === 'uniform' ? 'uniform-width' : 'equal-frequency quantile'} bins · Seed ${config.seed}`
  );
  lines.push('');
  lines.push('## Empirical Comparison Table (Held-Out Test Split)');
  lines.push('');
  lines.push('| Model | Calibration | ECE | MCE | Brier Score | Log Loss | ROC-AUC | ECE Δ |');
  lines.push('| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |');

  for (const modelId of MODEL_ORDER) {
    const res = models[modelId];
    for (const methodId of CALIBRATION_ORDER) {
      const v = res.variants[methodId];
      const m = v.metrics;
      const deltaStr =
        methodId === 'uncalibrated'
          ? 'Baseline'
          : `${v.eceReductionPct >= 0 ? '-' : '+'}${Math.abs(v.eceReductionPct).toFixed(1)}%`;
      lines.push(
        `| ${res.model.name} | ${v.calibrator.shortName} | ${m.ece.toFixed(4)} | ${m.mce.toFixed(4)} | ${m.brierScore.toFixed(4)} | ${m.logLoss.toFixed(4)} | ${m.rocAuc.toFixed(4)} | ${deltaStr} |`
      );
    }
  }

  lines.push('');
  lines.push('## Key Findings');
  lines.push('');

  const gbdtRaw = models.gbdt.variants.uncalibrated.metrics;
  const gbdtBestId = models.gbdt.bestMethodByEce;
  const gbdtBest = models.gbdt.variants[gbdtBestId];
  const rfRaw = models.random_forest.variants.uncalibrated.metrics;
  const rfBest = models.random_forest.variants[models.random_forest.bestMethodByEce];
  const lrRaw = models.logistic.variants.uncalibrated.metrics;

  lines.push(
    `1. **Ranking vs. Calibration Trade-off:** Gradient Boosted Trees achieved ${gbdtRaw.rocAuc.toFixed(4)} ROC-AUC (vs. ${lrRaw.rocAuc.toFixed(4)} for Logistic Regression), yet exhibited an uncalibrated ECE of ${gbdtRaw.ece.toFixed(4)} due to boosting overconfidence.`
  );
  lines.push(
    `2. **Post-Hoc Calibration Gains:** Applying ${gbdtBest.calibrator.name} to Gradient Boosted Trees reduced ECE from ${gbdtRaw.ece.toFixed(4)} to ${gbdtBest.metrics.ece.toFixed(4)} (${gbdtBest.eceReductionPct.toFixed(1)}% reduction) and Log Loss from ${gbdtRaw.logLoss.toFixed(4)} to ${gbdtBest.metrics.logLoss.toFixed(4)} while maintaining ${gbdtBest.metrics.rocAuc.toFixed(4)} ROC-AUC.`
  );
  lines.push(
    `3. **Bagged Tree Compression:** Random Forest produced an uncalibrated ECE of ${rfRaw.ece.toFixed(4)}; ${rfBest.calibrator.name} reduced its ECE to ${rfBest.metrics.ece.toFixed(4)} (${rfBest.eceReductionPct.toFixed(1)}% reduction) by restoring probability sharpness near the extremes.`
  );
  lines.push(
    '4. **Decision-Making Importance:** Calibrated probabilities align model scores directly with Bayes-optimal cost thresholds t* = C_FP / (C_FP + C_FN), turning ranking scores into trustworthy risk estimates.'
  );

  return lines.join('\n');
}

/**
 * Exports held-out test set predictions (raw + calibrated probabilities for every model) as CSV.
 */
export function buildPredictionsCsv(run: ExperimentRunResult, modelId: ModelId): string {
  const { splits, models } = run;
  const res = models[modelId];
  const header = [
    'sample_id',
    ...splits.metadata.features.map((f) => f.key),
    'actual_label',
    'true_probability',
    'prob_uncalibrated',
    'prob_platt',
    'prob_isotonic',
    'prob_temperature',
  ].join(',');

  const rows = splits.test.map((sample, i) =>
    [
      sample.id,
      ...sample.features,
      sample.label,
      sample.trueProb.toFixed(5),
      res.variants.uncalibrated.testProbs[i].toFixed(5),
      res.variants.platt.testProbs[i].toFixed(5),
      res.variants.isotonic.testProbs[i].toFixed(5),
      res.variants.temperature.testProbs[i].toFixed(5),
    ].join(',')
  );

  return [header, ...rows].join('\n');
}
