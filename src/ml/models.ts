import { createSeededRng } from './datasets';
import { ClassificationModel, DataSample } from './types';

function sigmoid(z: number): number {
  const clipped = Math.max(-30, Math.min(30, z));
  if (clipped >= 0) {
    const e = Math.exp(-clipped);
    return 1 / (1 + e);
  }
  const e = Math.exp(clipped);
  return e / (1 + e);
}

interface FeatureScaler {
  means: number[];
  stds: number[];
}

function fitScaler(samples: DataSample[]): FeatureScaler {
  const n = samples.length;
  const d = samples[0]?.features.length ?? 0;
  const means = new Array<number>(d).fill(0);
  const stds = new Array<number>(d).fill(1);

  for (let i = 0; i < n; i++) {
    const f = samples[i].features;
    for (let j = 0; j < d; j++) {
      means[j] += f[j];
    }
  }
  for (let j = 0; j < d; j++) {
    means[j] /= Math.max(1, n);
  }

  const vars = new Array<number>(d).fill(0);
  for (let i = 0; i < n; i++) {
    const f = samples[i].features;
    for (let j = 0; j < d; j++) {
      const diff = f[j] - means[j];
      vars[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    stds[j] = Math.sqrt(vars[j] / Math.max(1, n)) || 1;
  }

  return { means, stds };
}

function transformVector(features: number[], scaler: FeatureScaler): number[] {
  return features.map((v, j) => (v - scaler.means[j]) / scaler.stds[j]);
}

/**
 * Model 1: L2-Regularized Logistic Regression
 * Trained via Newton-Raphson / IRLS with small ridge regularization on standardized features.
 * Produces smooth linear log-odds; generally well-calibrated on linear boundaries but underfits
 * sharp nonlinear interactions.
 */
export function trainLogisticRegression(trainSamples: DataSample[]): ClassificationModel {
  const t0 = performance.now();
  const scaler = fitScaler(trainSamples);
  const n = trainSamples.length;
  const d = trainSamples[0]?.features.length ?? 0;

  const X = trainSamples.map((s) => transformVector(s.features, scaler));
  const y = trainSamples.map((s) => s.label);

  const weights = new Array<number>(d).fill(0);
  let bias = 0;

  const lr = 0.25;
  const l2 = 0.015;
  const epochs = 260;

  for (let epoch = 0; epoch < epochs; epoch++) {
    const gradW = new Array<number>(d).fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      let z = bias;
      const xi = X[i];
      for (let j = 0; j < d; j++) {
        z += weights[j] * xi[j];
      }
      const err = sigmoid(z) - y[i];
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * xi[j];
      }
    }

    const invN = 1 / n;
    const step = lr / (1 + epoch * 0.004);
    bias -= step * gradB * invN;
    for (let j = 0; j < d; j++) {
      weights[j] -= step * (gradW[j] * invN + l2 * weights[j]);
    }
  }

  const predictProbaSingle = (features: number[]): number => {
    let z = bias;
    for (let j = 0; j < d; j++) {
      z += weights[j] * ((features[j] - scaler.means[j]) / scaler.stds[j]);
    }
    return sigmoid(z);
  };

  return {
    id: 'logistic',
    name: 'Logistic Regression (L2)',
    shortName: 'Logistic Reg.',
    family: 'Linear Parametric',
    description:
      'Optimizes binary cross-entropy directly over standardized features. Naturally produces reasonably calibrated probabilities on linear regions, though misses nonlinear risk clusters.',
    predictProbaSingle,
    predictProbaBatch: (samples) => samples.map((s) => predictProbaSingle(s.features)),
    trainDurationMs: performance.now() - t0,
  };
}

// ============================================================================
// CART Classification Tree (used by Random Forest)
// ============================================================================

interface ClassTreeNode {
  isLeaf: boolean;
  prob: number;
  featureIndex?: number;
  threshold?: number;
  left?: ClassTreeNode;
  right?: ClassTreeNode;
}

function buildClassificationTree(
  indices: number[],
  samples: DataSample[],
  depth: number,
  maxDepth: number,
  minLeaf: number,
  mTry: number,
  rng: () => number
): ClassTreeNode {
  const n = indices.length;
  let posCount = 0;
  for (let i = 0; i < n; i++) {
    posCount += samples[indices[i]].label;
  }
  const prob = posCount / Math.max(1, n);

  if (depth >= maxDepth || n < minLeaf * 2 || posCount === 0 || posCount === n) {
    return { isLeaf: true, prob };
  }

  const d = samples[0].features.length;
  const featureOrder = Array.from({ length: d }, (_, idx) => idx);
  for (let i = featureOrder.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = featureOrder[i];
    featureOrder[i] = featureOrder[j];
    featureOrder[j] = tmp;
  }
  const candidateFeatures = featureOrder.slice(0, mTry);

  const parentGini = 1 - prob * prob - (1 - prob) * (1 - prob);
  let bestGain = 1e-6;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const fIdx of candidateFeatures) {
    // Evaluate quantile thresholds for speed and clean splits
    const vals = indices.map((idx) => samples[idx].features[fIdx]);
    vals.sort((a, b) => a - b);

    const nThresholds = 8;
    const tried = new Set<number>();
    for (let t = 1; t <= nThresholds; t++) {
      const qIdx = Math.min(n - 1, Math.floor((t * n) / (nThresholds + 1)));
      const thresh = vals[qIdx];
      if (tried.has(thresh)) continue;
      tried.add(thresh);

      let leftN = 0;
      let leftPos = 0;
      for (let i = 0; i < n; i++) {
        const s = samples[indices[i]];
        if (s.features[fIdx] <= thresh) {
          leftN++;
          leftPos += s.label;
        }
      }
      const rightN = n - leftN;
      if (leftN < minLeaf || rightN < minLeaf) continue;

      const rightPos = posCount - leftPos;
      const pL = leftPos / leftN;
      const pR = rightPos / rightN;
      const giniL = 1 - pL * pL - (1 - pL) * (1 - pL);
      const giniR = 1 - pR * pR - (1 - pR) * (1 - pR);
      const weightedGini = (leftN * giniL + rightN * giniR) / n;
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = thresh;
      }
    }
  }

  if (bestFeature === -1) {
    return { isLeaf: true, prob };
  }

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (samples[idx].features[bestFeature] <= bestThreshold) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  return {
    isLeaf: false,
    prob,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildClassificationTree(leftIndices, samples, depth + 1, maxDepth, minLeaf, mTry, rng),
    right: buildClassificationTree(rightIndices, samples, depth + 1, maxDepth, minLeaf, mTry, rng),
  };
}

function predictClassTree(node: ClassTreeNode, features: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    if (features[curr.featureIndex!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.prob;
}

/**
 * Model 2: Random Forest Classifier (Bootstrap Ensemble of CART Trees)
 * Averages class vote fractions across randomized trees. Typically exhibits strong ranking
 * (high ROC-AUC) while compressing raw probabilities away from 0 and 1 (underconfidence near extremes).
 */
export function trainRandomForest(trainSamples: DataSample[], seed: number): ClassificationModel {
  const t0 = performance.now();
  const rng = createSeededRng(seed + 101);
  const n = trainSamples.length;
  const d = trainSamples[0]?.features.length ?? 1;

  const nTrees = 30;
  const maxDepth = 5;
  const minLeaf = 8;
  const mTry = Math.max(2, Math.floor(Math.sqrt(d)));

  const trees: ClassTreeNode[] = [];
  for (let t = 0; t < nTrees; t++) {
    const bootstrapIndices = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      bootstrapIndices[i] = Math.floor(rng() * n);
    }
    trees.push(buildClassificationTree(bootstrapIndices, trainSamples, 0, maxDepth, minLeaf, mTry, rng));
  }

  const predictProbaSingle = (features: number[]): number => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictClassTree(trees[t], features);
    }
    return sum / trees.length;
  };

  return {
    id: 'random_forest',
    name: 'Random Forest (30 Trees)',
    shortName: 'Random Forest',
    family: 'Bagged Tree Ensemble',
    description:
      'Bootstrap-aggregated CART decision trees with random feature subsampling. Captures nonlinear interactions well, but averaging noisy trees compresses probabilities away from 0 and 1.',
    predictProbaSingle,
    predictProbaBatch: (samples) => samples.map((s) => predictProbaSingle(s.features)),
    trainDurationMs: performance.now() - t0,
  };
}

// ============================================================================
// Regression Tree (used by Gradient Boosted Decision Trees)
// ============================================================================

interface RegTreeNode {
  isLeaf: boolean;
  value: number;
  featureIndex?: number;
  threshold?: number;
  left?: RegTreeNode;
  right?: RegTreeNode;
}

function buildNewtonTree(
  indices: number[],
  samples: DataSample[],
  gradients: number[], // g_i = y_i - p_i
  hessians: number[], // h_i = p_i * (1 - p_i)
  depth: number,
  maxDepth: number,
  minLeaf: number,
  lambda: number
): RegTreeNode {
  const n = indices.length;
  let sumG = 0;
  let sumH = 0;
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    sumG += gradients[idx];
    sumH += hessians[idx];
  }
  // Newton-Raphson optimal leaf step in log-odds space
  const leafValue = sumG / (sumH + lambda);

  if (depth >= maxDepth || n < minLeaf * 2) {
    return { isLeaf: true, value: leafValue };
  }

  const d = samples[0].features.length;
  const parentScore = (sumG * sumG) / (sumH + lambda);
  let bestGain = 1e-5;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (let fIdx = 0; fIdx < d; fIdx++) {
    const vals = indices.map((idx) => samples[idx].features[fIdx]);
    vals.sort((a, b) => a - b);

    const nThresholds = 7;
    const tried = new Set<number>();
    for (let t = 1; t <= nThresholds; t++) {
      const qIdx = Math.min(n - 1, Math.floor((t * n) / (nThresholds + 1)));
      const thresh = vals[qIdx];
      if (tried.has(thresh)) continue;
      tried.add(thresh);

      let leftN = 0;
      let gL = 0;
      let hL = 0;
      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        if (samples[idx].features[fIdx] <= thresh) {
          leftN++;
          gL += gradients[idx];
          hL += hessians[idx];
        }
      }
      const rightN = n - leftN;
      if (leftN < minLeaf || rightN < minLeaf) continue;

      const gR = sumG - gL;
      const hR = sumH - hL;
      const gain =
        0.5 * ((gL * gL) / (hL + lambda) + (gR * gR) / (hR + lambda) - parentScore);

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = thresh;
      }
    }
  }

  if (bestFeature === -1) {
    return { isLeaf: true, value: leafValue };
  }

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (samples[idx].features[bestFeature] <= bestThreshold) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  return {
    isLeaf: false,
    value: leafValue,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildNewtonTree(leftIndices, samples, gradients, hessians, depth + 1, maxDepth, minLeaf, lambda),
    right: buildNewtonTree(rightIndices, samples, gradients, hessians, depth + 1, maxDepth, minLeaf, lambda),
  };
}

function predictRegTree(node: RegTreeNode, features: number[]): number {
  let curr = node;
  while (!curr.isLeaf) {
    if (features[curr.featureIndex!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.value;
}

/**
 * Model 3: Gradient Boosted Decision Trees (GBDT)
 * Stagewise additive Newton boosting of depth-3 trees in log-odds space.
 * Achieves strong discrimination (ROC-AUC) on nonlinear interactions, while characteristically
 * pushing raw log-odds toward overconfident extremes (classic boosting overconfidence).
 */
export function trainGradientBoostedTrees(trainSamples: DataSample[]): ClassificationModel {
  const t0 = performance.now();
  const n = trainSamples.length;
  const allIndices = Array.from({ length: n }, (_, i) => i);

  let posCount = 0;
  for (let i = 0; i < n; i++) posCount += trainSamples[i].label;
  const baseRate = Math.max(0.01, Math.min(0.99, posCount / Math.max(1, n)));
  const initialLogOdds = Math.log(baseRate / (1 - baseRate));

  const nEstimators = 55;
  const learningRate = 0.34;
  const maxDepth = 3;
  const minLeaf = 5;
  const lambda = 0.35;

  const rawScores = new Array<number>(n).fill(initialLogOdds);
  const trees: RegTreeNode[] = [];

  for (let m = 0; m < nEstimators; m++) {
    const gradients = new Array<number>(n);
    const hessians = new Array<number>(n);

    for (let i = 0; i < n; i++) {
      const p = sigmoid(rawScores[i]);
      gradients[i] = trainSamples[i].label - p;
      hessians[i] = Math.max(1e-4, p * (1 - p));
    }

    const tree = buildNewtonTree(
      allIndices,
      trainSamples,
      gradients,
      hessians,
      0,
      maxDepth,
      minLeaf,
      lambda
    );
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      rawScores[i] += learningRate * predictRegTree(tree, trainSamples[i].features);
    }
  }

  const predictProbaSingle = (features: number[]): number => {
    let score = initialLogOdds;
    for (let m = 0; m < trees.length; m++) {
      score += learningRate * predictRegTree(trees[m], features);
    }
    return sigmoid(score);
  };

  return {
    id: 'gbdt',
    name: 'Gradient Boosted Trees',
    shortName: 'Boosted Trees',
    family: 'Boosted Tree Ensemble',
    description:
      'Sequential Newton-boosted decision trees capturing complex nonlinear risk thresholds. Delivers strong ranking (ROC-AUC) but pushes raw probabilities toward overconfident extremes.',
    predictProbaSingle,
    predictProbaBatch: (samples) => samples.map((s) => predictProbaSingle(s.features)),
    trainDurationMs: performance.now() - t0,
  };
}
