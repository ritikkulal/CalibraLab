import { DataSample, DatasetId, DatasetMetadata, DatasetSplits } from './types';

export const DATASET_CATALOG: Record<DatasetId, DatasetMetadata> = {
  churn: {
    id: 'churn',
    name: 'Customer Churn Prediction',
    domain: 'Subscription Retention',
    positiveLabel: 'Churned',
    negativeLabel: 'Retained',
    actionLabel: 'Issue Retention Offer',
    summary:
      'Predicts 90-day SaaS subscription cancellation from tenure, usage decline, support escalation, and billing friction.',
    defaultCostFP: 45,
    defaultCostFN: 420,
    costUnit: '$',
    fpLabel: 'Retention discount cost (FP)',
    fnLabel: 'Lost customer LTV (FN)',
    features: [
      {
        key: 'tenureMonths',
        label: 'Account Tenure',
        unit: 'mo',
        min: 1,
        max: 48,
        step: 1,
        defaultValue: 14,
        description: 'Months since subscription activation',
      },
      {
        key: 'usageDropPct',
        label: '30-Day Usage Drop',
        unit: '%',
        min: -30,
        max: 90,
        step: 1,
        defaultValue: 28,
        description: 'Percentage decline in active weekly sessions',
      },
      {
        key: 'supportTickets',
        label: 'Support Escalations',
        unit: 'tickets',
        min: 0,
        max: 12,
        step: 1,
        defaultValue: 3,
        description: 'Open or escalated tickets in the last 60 days',
      },
      {
        key: 'monthlySpend',
        label: 'Monthly Recurring Spend',
        unit: '$',
        min: 20,
        max: 500,
        step: 10,
        defaultValue: 160,
        description: 'Current monthly plan billing amount',
      },
      {
        key: 'paymentDelays',
        label: 'Late Invoices',
        unit: 'count',
        min: 0,
        max: 6,
        step: 1,
        defaultValue: 1,
        description: 'Number of overdue payments in past year',
      },
      {
        key: 'npsScore',
        label: 'Product Satisfaction',
        unit: 'pts',
        min: 0,
        max: 10,
        step: 0.5,
        defaultValue: 6.0,
        description: 'Most recent in-app customer satisfaction rating',
      },
    ],
  },
  fraud: {
    id: 'fraud',
    name: 'Transaction Fraud Detection',
    domain: 'Payment Risk',
    positiveLabel: 'Fraudulent',
    negativeLabel: 'Legitimate',
    actionLabel: 'Block & Verify Card',
    summary:
      'Estimates probability of unauthorized card-not-present transactions under imbalanced prevalence and sharp velocity interactions.',
    defaultCostFP: 18,
    defaultCostFN: 680,
    costUnit: '$',
    fpLabel: 'Cardholder friction & review (FP)',
    fnLabel: 'Unrecovered chargeback loss (FN)',
    features: [
      {
        key: 'amountZScore',
        label: 'Amount Deviation',
        unit: 'σ',
        min: -1.5,
        max: 6.0,
        step: 0.1,
        defaultValue: 2.1,
        description: 'Standard deviations above cardholder average ticket',
      },
      {
        key: 'velocity1h',
        label: '1-Hour Tx Velocity',
        unit: 'tx/hr',
        min: 1,
        max: 15,
        step: 1,
        defaultValue: 4,
        description: 'Authorization attempts in the trailing 60 minutes',
      },
      {
        key: 'geoDistanceKm',
        label: 'Geo-Location Jump',
        unit: 'km',
        min: 0,
        max: 5000,
        step: 50,
        defaultValue: 850,
        description: 'Distance from last verified chip transaction',
      },
      {
        key: 'deviceNovelty',
        label: 'Device Risk Index',
        unit: 'idx',
        min: 0,
        max: 1,
        step: 0.05,
        defaultValue: 0.65,
        description: 'Unrecognized fingerprint and proxy risk score',
      },
      {
        key: 'merchantRisk',
        label: 'Merchant Chargeback Rate',
        unit: '%',
        min: 0,
        max: 10,
        step: 0.2,
        defaultValue: 3.4,
        description: 'Historical fraud rate for merchant category',
      },
      {
        key: 'cardAgeDays',
        label: 'Account History',
        unit: 'days',
        min: 5,
        max: 1200,
        step: 15,
        defaultValue: 240,
        description: 'Days since card issuance and activation',
      },
    ],
  },
  disease: {
    id: 'disease',
    name: 'Clinical Disease Screening',
    domain: 'Preventive Diagnostics',
    positiveLabel: 'Condition Present',
    negativeLabel: 'Negative',
    actionLabel: 'Order Confirmatory Biopsy',
    summary:
      'Scores diagnostic probability of cardiometabolic syndrome from age, inflammatory biomarkers, blood pressure, and clinical history.',
    defaultCostFP: 260,
    defaultCostFN: 4800,
    costUnit: '$',
    fpLabel: 'Confirmatory testing cost (FP)',
    fnLabel: 'Delayed diagnosis cost (FN)',
    features: [
      {
        key: 'age',
        label: 'Patient Age',
        unit: 'yrs',
        min: 22,
        max: 85,
        step: 1,
        defaultValue: 58,
        description: 'Chronological age at screening visit',
      },
      {
        key: 'biomarkerCrp',
        label: 'Inflammatory Marker',
        unit: 'mg/L',
        min: 0.2,
        max: 14.0,
        step: 0.2,
        defaultValue: 5.4,
        description: 'High-sensitivity C-reactive protein level',
      },
      {
        key: 'systolicBp',
        label: 'Systolic Blood Pressure',
        unit: 'mmHg',
        min: 95,
        max: 195,
        step: 1,
        defaultValue: 142,
        description: 'Resting brachial systolic pressure',
      },
      {
        key: 'bmi',
        label: 'Body Mass Index',
        unit: 'kg/m²',
        min: 18,
        max: 44,
        step: 0.5,
        defaultValue: 30.5,
        description: 'Weight-to-height squared clinical ratio',
      },
      {
        key: 'glucoseFasting',
        label: 'Fasting Glucose',
        unit: 'mg/dL',
        min: 70,
        max: 210,
        step: 2,
        defaultValue: 118,
        description: 'Overnight fasting venous plasma glucose',
      },
      {
        key: 'symptomIndex',
        label: 'Clinical Symptom Score',
        unit: 'pts',
        min: 0,
        max: 10,
        step: 0.5,
        defaultValue: 4.5,
        description: 'Standardized composite intake symptom index',
      },
    ],
  },
};

/**
 * Deterministic Mulberry32 PRNG for reproducible ML experiments.
 */
export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleNormal(rng: () => number): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

/**
 * Computes ground-truth conditional probability P(Y=1 | X) for a synthetic domain vector,
 * intentionally incorporating nonlinear thresholds and interaction effects so tree-based
 * ensembles out-rank linear models while exhibiting real calibration distortions.
 */
export function computeTrueProbability(datasetId: DatasetId, x: number[]): number {
  if (datasetId === 'churn') {
    const [tenure, usageDrop, tickets, spend, delays, nps] = x;
    const zTenure = (tenure - 18) / 12;
    const zUsage = (usageDrop - 15) / 22;
    const zTickets = (tickets - 2.2) / 2.1;
    const zSpend = (spend - 150) / 110;
    const zDelays = (delays - 0.8) / 1.2;
    const zNps = (nps - 6.8) / 2.0;

    // Nonlinear risk interactions (e.g., high usage drop + escalated tickets + low tenure)
    const interaction1 = usageDrop > 32 && tickets >= 3 ? 1.45 : 0;
    const interaction2 = tenure < 8 && nps < 5.5 ? 1.15 : 0;
    const loyaltyShield = tenure > 28 && nps > 7.5 ? -1.1 : 0;

    const logit =
      -1.15 -
      0.72 * zTenure +
      1.05 * zUsage +
      0.78 * zTickets +
      0.28 * zSpend +
      0.64 * zDelays -
      0.86 * zNps +
      0.42 * zUsage * zTickets +
      interaction1 +
      interaction2 +
      loyaltyShield;

    return sigmoid(logit);
  }

  if (datasetId === 'fraud') {
    const [amountZ, velocity, geoKm, deviceNovelty, merchantRisk, cardAge] = x;
    const zAmt = (amountZ - 0.8) / 1.4;
    const zVel = (velocity - 2.5) / 2.4;
    const zGeo = (Math.log1p(geoKm) - 3.5) / 2.2;
    const zDev = (deviceNovelty - 0.32) / 0.25;
    const zMerch = (merchantRisk - 2.2) / 1.9;
    const zAge = (cardAge - 360) / 280;

    const velocitySpike = velocity >= 5 && deviceNovelty > 0.65 ? 2.1 : 0;
    const geoAmountJump = geoKm > 1200 && amountZ > 2.2 ? 1.75 : 0;
    const trustedCardShield = cardAge > 600 && deviceNovelty < 0.25 ? -1.35 : 0;

    const logit =
      -2.45 +
      0.95 * zAmt +
      0.88 * zVel +
      0.74 * zGeo +
      1.18 * zDev +
      0.56 * zMerch -
      0.52 * zAge +
      0.55 * zAmt * zDev +
      velocitySpike +
      geoAmountJump +
      trustedCardShield;

    return sigmoid(logit);
  }

  // Clinical disease screening
  const [age, crp, sbp, bmi, glucose, symptom] = x;
  const zAge = (age - 52) / 14;
  const zCrp = (crp - 3.2) / 2.8;
  const zSbp = (sbp - 128) / 18;
  const zBmi = (bmi - 27) / 5.2;
  const zGluc = (glucose - 104) / 24;
  const zSymp = (symptom - 3.5) / 2.3;

  const metabolicCluster = glucose > 126 && sbp > 140 && bmi > 30 ? 1.55 : 0;
  const acuteBiomarker = crp > 6.5 && symptom > 5.5 ? 1.35 : 0;
  const lowRiskBuffer = age < 40 && crp < 2.0 && glucose < 95 ? -1.25 : 0;

  const logit =
    -1.65 +
    0.72 * zAge +
    0.94 * zCrp +
    0.66 * zSbp +
    0.48 * zBmi +
    0.85 * zGluc +
    0.76 * zSymp +
    0.38 * zCrp * zGluc +
    metabolicCluster +
    acuteBiomarker +
    lowRiskBuffer;

  return sigmoid(logit);
}

function sampleFeatures(datasetId: DatasetId, rng: () => number): number[] {
  const n = () => sampleNormal(rng);

  if (datasetId === 'churn') {
    const tenure = clamp(Math.round(18 + n() * 13), 1, 48);
    const usageDrop = clamp(Math.round(14 + n() * 24), -30, 90);
    const tickets = clamp(Math.round(Math.max(0, 1.8 + Math.abs(n()) * 2.2 + (usageDrop > 30 ? 1.2 : 0))), 0, 12);
    const spend = clamp(Math.round((140 + n() * 110) / 10) * 10, 20, 500);
    const delays = clamp(Math.round(Math.max(0, 0.4 + Math.abs(n()) * 1.1)), 0, 6);
    const nps = clamp(Math.round((7.0 - usageDrop * 0.025 + n() * 1.8) * 2) / 2, 0, 10);
    return [tenure, usageDrop, tickets, spend, delays, nps];
  }

  if (datasetId === 'fraud') {
    const isAnomalyTail = rng() < 0.18;
    const amountZ = clamp(
      Number(((isAnomalyTail ? 2.1 : 0.4) + n() * (isAnomalyTail ? 1.3 : 0.9)).toFixed(2)),
      -1.5,
      6.0
    );
    const velocity = clamp(Math.round((isAnomalyTail ? 5.2 : 1.9) + Math.abs(n()) * 2.0), 1, 15);
    const geoKm = clamp(
      Math.round(Math.exp((isAnomalyTail ? 6.2 : 2.6) + n() * 1.5) / 10) * 10,
      0,
      5000
    );
    const deviceNovelty = clamp(
      Number(((isAnomalyTail ? 0.68 : 0.24) + n() * 0.22).toFixed(2)),
      0,
      1
    );
    const merchantRisk = clamp(Number((2.1 + Math.abs(n()) * 2.1).toFixed(1)), 0, 10);
    const cardAge = clamp(Math.round(420 + n() * 310), 5, 1200);
    return [amountZ, velocity, geoKm, deviceNovelty, merchantRisk, cardAge];
  }

  // Clinical disease screening
  const age = clamp(Math.round(52 + n() * 14), 22, 85);
  const bmi = clamp(Number((27.2 + n() * 5.2).toFixed(1)), 18, 44);
  const sbp = clamp(Math.round(118 + (age - 40) * 0.45 + (bmi - 25) * 0.8 + n() * 15), 95, 195);
  const glucose = clamp(Math.round(96 + (bmi - 25) * 1.8 + n() * 22), 70, 210);
  const crp = clamp(Number((2.4 + Math.abs(n()) * 2.7 + (bmi > 31 ? 1.3 : 0)).toFixed(1)), 0.2, 14.0);
  const symptom = clamp(Math.round((3.0 + (crp > 5 ? 1.5 : 0) + n() * 2.1) * 2) / 2, 0, 10);
  return [age, crp, sbp, bmi, glucose, symptom];
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

/**
 * Generates a realistic synthetic dataset and performs a strict stratified
 * 60% Train / 20% Calibration / 20% Test split to prevent calibration data leakage.
 */
export function generateStratifiedDataset(
  datasetId: DatasetId,
  sampleSize: number,
  seed: number
): DatasetSplits {
  const rng = createSeededRng(seed);
  const metadata = DATASET_CATALOG[datasetId];

  const positives: DataSample[] = [];
  const negatives: DataSample[] = [];

  for (let i = 0; i < sampleSize; i++) {
    const features = sampleFeatures(datasetId, rng);
    const trueProb = computeTrueProbability(datasetId, features);
    const label: 0 | 1 = rng() < trueProb ? 1 : 0;
    const sample: DataSample = { id: i + 1, features, label, trueProb };
    if (label === 1) {
      positives.push(sample);
    } else {
      negatives.push(sample);
    }
  }

  shuffleInPlace(positives, rng);
  shuffleInPlace(negatives, rng);

  const splitClass = (items: DataSample[]) => {
    const nTrain = Math.floor(items.length * 0.6);
    const nCal = Math.floor(items.length * 0.2);
    return {
      train: items.slice(0, nTrain),
      cal: items.slice(nTrain, nTrain + nCal),
      test: items.slice(nTrain + nCal),
    };
  };

  const posSplit = splitClass(positives);
  const negSplit = splitClass(negatives);

  const train = shuffleInPlace([...posSplit.train, ...negSplit.train], rng);
  const calibration = shuffleInPlace([...posSplit.cal, ...negSplit.cal], rng);
  const test = shuffleInPlace([...posSplit.test, ...negSplit.test], rng);

  const baseRate = positives.length / Math.max(1, sampleSize);

  return {
    metadata,
    train,
    calibration,
    test,
    baseRate,
  };
}
