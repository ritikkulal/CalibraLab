import { CalibrationMethodId, Calibrator } from './types';

const EPS = 1e-6;

function clampProb(p: number): number {
  return Math.max(EPS, Math.min(1 - EPS, p));
}

function logit(p: number): number {
  const c = clampProb(p);
  return Math.log(c / (1 - c));
}

function sigmoid(z: number): number {
  const clipped = Math.max(-30, Math.min(30, z));
  if (clipped >= 0) {
    const e = Math.exp(-clipped);
    return 1 / (1 + e);
  }
  const e = Math.exp(clipped);
  return e / (1 + e);
}

function sampleTransferCurve(transform: (p: number) => number): Array<{ raw: number; calibrated: number }> {
  const pts: Array<{ raw: number; calibrated: number }> = [];
  const steps = 60;
  for (let i = 0; i <= steps; i++) {
    const raw = i / steps;
    pts.push({
      raw,
      calibrated: transform(raw),
    });
  }
  return pts;
}

/**
 * Identity pass-through representing raw uncalibrated model output.
 */
export function createIdentityCalibrator(): Calibrator {
  const transformSingle = (p: number) => Math.max(0, Math.min(1, p));
  return {
    id: 'uncalibrated',
    name: 'Uncalibrated (Raw)',
    shortName: 'Uncalibrated',
    summary: 'Direct probability output from the base classifier without post-hoc recalibration.',
    paramsDescription: 'Identity map f(p) = p',
    transformSingle,
    transformBatch: (rawProbs) => rawProbs.map(transformSingle),
    transferCurve: sampleTransferCurve(transformSingle),
  };
}

/**
 * Platt Scaling (Logistic / Sigmoid Calibration)
 * Fits P(y=1 | p) = sigmoid(a * logit(p) + b) on a held-out calibration split using
 * Platt target smoothing and damped Newton-Raphson optimization.
 */
export function fitPlattCalibrator(calProbs: number[], calLabels: Array<0 | 1>): Calibrator {
  const n = calProbs.length;
  let nPos = 0;
  for (let i = 0; i < n; i++) nPos += calLabels[i];
  const nNeg = n - nPos;

  // Platt (1999) target smoothing prevents extreme log-odds divergence
  const hiTarget = (nPos + 1) / (nPos + 2);
  const loTarget = 1 / (nNeg + 2);

  const scores = calProbs.map(logit);
  const targets = calLabels.map((y) => (y === 1 ? hiTarget : loTarget));

  let a = 1.0;
  let b = 0.0;

  const evalLoss = (slope: number, intercept: number): number => {
    let loss = 0;
    for (let i = 0; i < n; i++) {
      const z = slope * scores[i] + intercept;
      const t = targets[i];
      // Numerically stable negative log-likelihood
      loss += z >= 0 ? (1 - t) * z + Math.log1p(Math.exp(-z)) : -t * z + Math.log1p(Math.exp(z));
    }
    return loss / n + 1e-4 * ((slope - 1) * (slope - 1) + intercept * intercept);
  };

  for (let iter = 0; iter < 50; iter++) {
    let gA = 2e-4 * (a - 1);
    let gB = 2e-4 * b;
    let hAA = 2e-4;
    let hBB = 2e-4;
    let hAB = 0;

    for (let i = 0; i < n; i++) {
      const s = scores[i];
      const p = sigmoid(a * s + b);
      const d = p - targets[i];
      const w = Math.max(1e-6, p * (1 - p));

      gA += (d * s) / n;
      gB += d / n;
      hAA += (w * s * s) / n;
      hBB += w / n;
      hAB += (w * s) / n;
    }

    const det = hAA * hBB - hAB * hAB;
    if (Math.abs(det) < 1e-12) break;

    const stepA = (hBB * gA - hAB * gB) / det;
    const stepB = (hAA * gB - hAB * gA) / det;

    if (Math.abs(stepA) < 1e-7 && Math.abs(stepB) < 1e-7) break;

    const currLoss = evalLoss(a, b);
    let alpha = 1.0;
    while (alpha >= 1e-4) {
      const candA = a - alpha * stepA;
      const candB = b - alpha * stepB;
      if (evalLoss(candA, candB) <= currLoss + 1e-12) {
        a = candA;
        b = candB;
        break;
      }
      alpha *= 0.5;
    }
  }

  // Enforce non-negative slope for monotonicity
  if (a < 0.05) a = 0.05;

  const transformSingle = (p: number): number => sigmoid(a * logit(p) + b);

  return {
    id: 'platt',
    name: 'Platt Scaling (Sigmoid)',
    shortName: 'Platt Scaling',
    summary:
      'Parametric logistic recalibration on raw log-odds. Corrects global overconfidence, underconfidence, and base-rate shift with only two parameters.',
    paramsDescription: `σ(${a.toFixed(3)} · logit(p) ${b >= 0 ? '+' : '−'} ${Math.abs(b).toFixed(3)})`,
    transformSingle,
    transformBatch: (rawProbs) => rawProbs.map(transformSingle),
    transferCurve: sampleTransferCurve(transformSingle),
  };
}

/**
 * Temperature Scaling
 * Single-parameter logit calibration P(y=1 | p) = sigmoid(logit(p) / T) minimizing NLL
 * on the calibration set via golden-section search. Strictly preserves ROC-AUC.
 */
export function fitTemperatureCalibrator(calProbs: number[], calLabels: Array<0 | 1>): Calibrator {
  const n = calProbs.length;
  const scores = calProbs.map(logit);

  const evalNll = (logT: number): number => {
    const T = Math.exp(logT);
    let loss = 0;
    for (let i = 0; i < n; i++) {
      const z = scores[i] / T;
      const y = calLabels[i];
      loss += z >= 0 ? (1 - y) * z + Math.log1p(Math.exp(-z)) : -y * z + Math.log1p(Math.exp(z));
    }
    return loss / n;
  };

  // Golden-section search on log(T) in [-1.8, 2.2] -> T in [0.165, 9.03]
  const phi = (Math.sqrt(5) - 1) / 2;
  let lo = -1.8;
  let hi = 2.2;
  let c = hi - phi * (hi - lo);
  let d = lo + phi * (hi - lo);
  let fc = evalNll(c);
  let fd = evalNll(d);

  for (let iter = 0; iter < 55; iter++) {
    if (fc < fd) {
      hi = d;
      d = c;
      fd = fc;
      c = hi - phi * (hi - lo);
      fc = evalNll(c);
    } else {
      lo = c;
      c = d;
      fc = fd;
      d = lo + phi * (hi - lo);
      fd = evalNll(d);
    }
  }

  const optimalT = Math.exp(0.5 * (lo + hi));
  const transformSingle = (p: number): number => sigmoid(logit(p) / optimalT);

  const interpretation =
    optimalT > 1.06
      ? 'softens overconfident logits'
      : optimalT < 0.94
        ? 'sharpens compressed logits'
        : 'near-unit temperature';

  return {
    id: 'temperature',
    name: 'Temperature Scaling',
    shortName: 'Temp. Scaling',
    summary:
      'Single-parameter logit scaling dividing raw log-odds by optimal temperature T. Strictly monotonic and highly resistant to overfitting on small calibration sets.',
    paramsDescription: `T = ${optimalT.toFixed(3)} (${interpretation})`,
    transformSingle,
    transformBatch: (rawProbs) => rawProbs.map(transformSingle),
    transferCurve: sampleTransferCurve(transformSingle),
  };
}

interface PavaBlock {
  minX: number;
  maxX: number;
  sumX: number;
  sumY: number;
  weight: number;
  meanY: number;
  centroidX: number;
}

/**
 * Isotonic Regression via Pool Adjacent Violators Algorithm (PAVA)
 * Fits a non-parametric monotonic step function minimizing squared error on the calibration set,
 * then applies piecewise-linear interpolation between block centroids for smooth scoring.
 */
export function fitIsotonicCalibrator(calProbs: number[], calLabels: Array<0 | 1>): Calibrator {
  const n = calProbs.length;
  const pairs = calProbs.map((p, i) => ({ x: p, y: calLabels[i] }));
  pairs.sort((a, b) => a.x - b.x);

  // Merge exact duplicate x values first
  const blocks: PavaBlock[] = [];
  for (let i = 0; i < n; i++) {
    const { x, y } = pairs[i];
    const last = blocks[blocks.length - 1];
    if (last && Math.abs(last.maxX - x) < 1e-12) {
      last.sumX += x;
      last.sumY += y;
      last.weight += 1;
      last.meanY = last.sumY / last.weight;
      last.centroidX = last.sumX / last.weight;
    } else {
      blocks.push({
        minX: x,
        maxX: x,
        sumX: x,
        sumY: y,
        weight: 1,
        meanY: y,
        centroidX: x,
      });
    }

    // Pool adjacent violators while monotonic constraint is violated
    while (blocks.length >= 2) {
      const b2 = blocks[blocks.length - 1];
      const b1 = blocks[blocks.length - 2];
      if (b1.meanY > b2.meanY) {
        b1.maxX = b2.maxX;
        b1.sumX += b2.sumX;
        b1.sumY += b2.sumY;
        b1.weight += b2.weight;
        b1.meanY = b1.sumY / b1.weight;
        b1.centroidX = b1.sumX / b1.weight;
        blocks.pop();
      } else {
        break;
      }
    }
  }

  // Light Laplace-style boundary clamping avoids 0/1 infinite log-loss on test outliers
  const knots = blocks.map((b) => ({
    x: b.centroidX,
    y: Math.max(0.002, Math.min(0.998, b.meanY)),
  }));

  const transformSingle = (p: number): number => {
    if (knots.length === 0) return p;
    if (p <= knots[0].x) return knots[0].y;
    if (p >= knots[knots.length - 1].x) return knots[knots.length - 1].y;

    // Binary search for enclosing interval
    let lo = 0;
    let hi = knots.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (knots[mid].x <= p) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    const k0 = knots[lo];
    const k1 = knots[hi];
    const span = k1.x - k0.x;
    if (span <= 1e-12) return 0.5 * (k0.y + k1.y);
    const t = (p - k0.x) / span;
    return k0.y + t * (k1.y - k0.y);
  };

  return {
    id: 'isotonic',
    name: 'Isotonic Regression (PAVA)',
    shortName: 'Isotonic Reg.',
    summary:
      'Non-parametric monotonic calibration via Pool Adjacent Violators. Adapts to arbitrary S-shaped or asymmetric probability distortions without parametric assumptions.',
    paramsDescription: `${knots.length} monotonic step intervals (PAVA)`,
    transformSingle,
    transformBatch: (rawProbs) => rawProbs.map(transformSingle),
    transferCurve: sampleTransferCurve(transformSingle),
  };
}

export function fitAllCalibrators(
  calProbs: number[],
  calLabels: Array<0 | 1>
): Record<CalibrationMethodId, Calibrator> {
  return {
    uncalibrated: createIdentityCalibrator(),
    platt: fitPlattCalibrator(calProbs, calLabels),
    isotonic: fitIsotonicCalibrator(calProbs, calLabels),
    temperature: fitTemperatureCalibrator(calProbs, calLabels),
  };
}
