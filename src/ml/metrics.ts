import {
  BinningStrategy,
  BrierDecomposition,
  CalibrationMetrics,
  DecisionOutcome,
  ReliabilityBin,
} from './types';

const LOG_EPS = 1e-7;

/**
 * Computes ROC-AUC via the exact rank-sum / Mann-Whitney U method (handles ties properly).
 */
export function computeRocAuc(probs: number[], labels: Array<0 | 1>): number {
  const n = probs.length;
  let nPos = 0;
  let nNeg = 0;
  const items = probs.map((p, i) => {
    if (labels[i] === 1) nPos++;
    else nNeg++;
    return { p, y: labels[i] };
  });
  if (nPos === 0 || nNeg === 0) return 0.5;

  items.sort((a, b) => a.p - b.p);

  let rankSumPos = 0;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && items[j + 1].p === items[i].p) {
      j++;
    }
    // Average 1-based rank for tied block [i..j]
    const avgRank = 0.5 * (i + 1 + (j + 1));
    for (let k = i; k <= j; k++) {
      if (items[k].y === 1) {
        rankSumPos += avgRank;
      }
    }
    i = j + 1;
  }

  return (rankSumPos - (nPos * (nPos + 1)) / 2) / (nPos * nNeg);
}

/**
 * Computes Binary Cross-Entropy (Log Loss).
 */
export function computeLogLoss(probs: number[], labels: Array<0 | 1>): number {
  const n = probs.length;
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const p = Math.max(LOG_EPS, Math.min(1 - LOG_EPS, probs[i]));
    sum += labels[i] === 1 ? -Math.log(p) : -Math.log(1 - p);
  }
  return sum / n;
}

/**
 * Computes Brier Score: mean squared error of probabilistic predictions.
 */
export function computeBrierScore(probs: number[], labels: Array<0 | 1>): number {
  const n = probs.length;
  if (n === 0) return 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const diff = probs[i] - labels[i];
    sum += diff * diff;
  }
  return sum / n;
}

/**
 * Builds reliability bins (uniform width or equal-frequency quantile bins) and calculates
 * ECE, MCE, Murphy Brier decomposition (Reliability, Resolution, Uncertainty), Log Loss,
 * ROC-AUC, and a 20-bin probability distribution histogram.
 */
export function evaluateCalibration(
  probs: number[],
  labels: Array<0 | 1>,
  numBins: number,
  strategy: BinningStrategy
): CalibrationMetrics {
  const n = probs.length;
  const totalPos = labels.reduce<number>((acc, y) => acc + y, 0);
  const empiricalBaseRate = n > 0 ? totalPos / n : 0;
  const meanPredictedProb = n > 0 ? probs.reduce((acc, p) => acc + p, 0) / n : 0;

  const bins: ReliabilityBin[] = [];

  if (strategy === 'uniform') {
    const bucketItems: Array<Array<{ p: number; y: number }>> = Array.from(
      { length: numBins },
      () => []
    );
    for (let i = 0; i < n; i++) {
      const p = Math.max(0, Math.min(1, probs[i]));
      const bIdx = Math.min(numBins - 1, Math.floor(p * numBins));
      bucketItems[bIdx].push({ p, y: labels[i] });
    }

    for (let b = 0; b < numBins; b++) {
      const items = bucketItems[b];
      const lower = b / numBins;
      const upper = (b + 1) / numBins;
      const count = items.length;
      if (count === 0) {
        bins.push({
          index: b,
          lower,
          upper,
          midpoint: 0.5 * (lower + upper),
          count: 0,
          fraction: 0,
          meanPredicted: 0.5 * (lower + upper),
          empiricalPositiveRate: 0,
          calibrationGap: 0,
          absGap: 0,
        });
      } else {
        const meanP = items.reduce((s, it) => s + it.p, 0) / count;
        const empRate = items.reduce((s, it) => s + it.y, 0) / count;
        const gap = meanP - empRate;
        bins.push({
          index: b,
          lower,
          upper,
          midpoint: 0.5 * (lower + upper),
          count,
          fraction: count / n,
          meanPredicted: meanP,
          empiricalPositiveRate: empRate,
          calibrationGap: gap,
          absGap: Math.abs(gap),
        });
      }
    }
  } else {
    // Quantile (equal-mass) binning for sharper calibration inspection on imbalanced data
    const sorted = probs.map((p, i) => ({ p, y: labels[i] })).sort((a, b) => a.p - b.p);
    for (let b = 0; b < numBins; b++) {
      const start = Math.floor((b * n) / numBins);
      const end = Math.floor(((b + 1) * n) / numBins);
      const items = sorted.slice(start, end);
      const count = items.length;
      if (count === 0) continue;
      const lower = items[0].p;
      const upper = items[count - 1].p;
      const meanP = items.reduce((s, it) => s + it.p, 0) / count;
      const empRate = items.reduce((s, it) => s + it.y, 0) / count;
      const gap = meanP - empRate;
      bins.push({
        index: b,
        lower,
        upper,
        midpoint: 0.5 * (lower + upper),
        count,
        fraction: count / n,
        meanPredicted: meanP,
        empiricalPositiveRate: empRate,
        calibrationGap: gap,
        absGap: Math.abs(gap),
      });
    }
  }

  let ece = 0;
  let mce = 0;
  let reliability = 0;
  let resolution = 0;

  for (const bin of bins) {
    if (bin.count === 0) continue;
    ece += bin.fraction * bin.absGap;
    if (bin.absGap > mce) mce = bin.absGap;
    // Murphy (1973) Brier decomposition terms
    reliability += bin.fraction * (bin.meanPredicted - bin.empiricalPositiveRate) ** 2;
    resolution += bin.fraction * (bin.empiricalPositiveRate - empiricalBaseRate) ** 2;
  }

  const uncertainty = empiricalBaseRate * (1 - empiricalBaseRate);
  const brierScore = computeBrierScore(probs, labels);
  const brierDecomposition: BrierDecomposition = {
    brierScore,
    reliability,
    resolution,
    uncertainty,
  };

  // Fixed 20-bin histogram for visual score density comparison
  const histBins = 20;
  const histCounts = new Array<number>(histBins).fill(0);
  for (let i = 0; i < n; i++) {
    const p = Math.max(0, Math.min(1, probs[i]));
    const idx = Math.min(histBins - 1, Math.floor(p * histBins));
    histCounts[idx]++;
  }
  const histogram = histCounts.map((count, i) => ({
    lower: i / histBins,
    upper: (i + 1) / histBins,
    count,
    fraction: n > 0 ? count / n : 0,
  }));

  return {
    ece,
    mce,
    brierScore,
    brierDecomposition,
    logLoss: computeLogLoss(probs, labels),
    rocAuc: computeRocAuc(probs, labels),
    meanPredictedProb,
    empiricalBaseRate,
    biasError: meanPredictedProb - empiricalBaseRate,
    bins,
    histogram,
  };
}

/**
 * Evaluates real-world asymmetric decision cost at a probability threshold t.
 * Under Bayes decision theory, given FP cost C_FP and FN cost C_FN,
 * the optimal threshold for a perfectly calibrated probability score is:
 *   t* = C_FP / (C_FP + C_FN)
 */
export function evaluateDecisionAtThreshold(
  probs: number[],
  labels: Array<0 | 1>,
  threshold: number,
  costFP: number,
  costFN: number
): DecisionOutcome {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let expectedCostAtScore = 0;

  for (let i = 0; i < probs.length; i++) {
    const flagged = probs[i] >= threshold;
    const y = labels[i];
    if (flagged) {
      expectedCostAtScore += (1 - probs[i]) * costFP;
      if (y === 1) tp++;
      else fp++;
    } else {
      expectedCostAtScore += probs[i] * costFN;
      if (y === 1) fn++;
      else tn++;
    }
  }

  const n = Math.max(1, probs.length);
  const flaggedCount = tp + fp;
  const totalCost = fp * costFP + fn * costFN;

  return {
    threshold,
    tp,
    fp,
    tn,
    fn,
    flaggedCount,
    flaggedRate: flaggedCount / n,
    precision: flaggedCount > 0 ? tp / flaggedCount : 0,
    recall: tp + fn > 0 ? tp / (tp + fn) : 0,
    totalCost,
    avgCostPerCase: totalCost / n,
    expectedCostAtScore,
  };
}

/**
 * Sweeps decision thresholds from 0.02 to 0.96 to plot realized empirical cost curves
 * for uncalibrated vs. calibrated probability models.
 */
export function sweepDecisionCosts(
  probs: number[],
  labels: Array<0 | 1>,
  costFP: number,
  costFN: number
): Array<{ threshold: number; avgCost: number; totalCost: number; flaggedRate: number }> {
  const results: Array<{ threshold: number; avgCost: number; totalCost: number; flaggedRate: number }> = [];
  for (let step = 2; step <= 96; step += 2) {
    const t = step / 100;
    const out = evaluateDecisionAtThreshold(probs, labels, t, costFP, costFN);
    results.push({
      threshold: t,
      avgCost: out.avgCostPerCase,
      totalCost: out.totalCost,
      flaggedRate: out.flaggedRate,
    });
  }
  return results;
}
