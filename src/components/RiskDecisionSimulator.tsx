import React, { useEffect, useMemo, useState } from 'react';
import { computeTrueProbability } from '../ml/datasets';
import { evaluateDecisionAtThreshold, sweepDecisionCosts } from '../ml/metrics';
import { MODEL_ORDER } from '../ml/pipeline';
import { CalibrationMethodId, ExperimentRunResult, ModelId } from '../ml/types';

interface RiskDecisionSimulatorProps {
  run: ExperimentRunResult;
  selectedModel: ModelId;
  selectedMethod: CalibrationMethodId;
}

export const RiskDecisionSimulator: React.FC<RiskDecisionSimulatorProps> = ({
  run,
  selectedModel,
  selectedMethod,
}) => {
  const meta = run.splits.metadata;
  const [costFP, setCostFP] = useState<number>(meta.defaultCostFP);
  const [costFN, setCostFN] = useState<number>(meta.defaultCostFN);
  const [featureValues, setFeatureValues] = useState<number[]>(() =>
    meta.features.map((f) => f.defaultValue)
  );
  const [loadedCaseLabel, setLoadedCaseLabel] = useState<string>('Custom scenario');

  // Reset defaults when dataset changes
  useEffect(() => {
    setCostFP(meta.defaultCostFP);
    setCostFN(meta.defaultCostFN);
    setFeatureValues(meta.features.map((f) => f.defaultValue));
    setLoadedCaseLabel('Default domain profile');
  }, [meta]);

  const activeCalMethod: CalibrationMethodId =
    selectedMethod === 'uncalibrated'
      ? run.models[selectedModel].bestMethodByEce
      : selectedMethod;

  const modelRes = run.models[selectedModel];
  const testLabels = useMemo(() => run.splits.test.map((s) => s.label), [run.splits.test]);

  const bayesThreshold = useMemo(() => {
    const denom = costFP + costFN;
    if (denom <= 0) return 0.5;
    return Math.max(0.02, Math.min(0.95, costFP / denom));
  }, [costFP, costFN]);

  const rawOutcome = useMemo(
    () =>
      evaluateDecisionAtThreshold(
        modelRes.variants.uncalibrated.testProbs,
        testLabels,
        bayesThreshold,
        costFP,
        costFN
      ),
    [modelRes, testLabels, bayesThreshold, costFP, costFN]
  );

  const calOutcome = useMemo(
    () =>
      evaluateDecisionAtThreshold(
        modelRes.variants[activeCalMethod].testProbs,
        testLabels,
        bayesThreshold,
        costFP,
        costFN
      ),
    [modelRes, activeCalMethod, testLabels, bayesThreshold, costFP, costFN]
  );

  const rawSweep = useMemo(
    () =>
      sweepDecisionCosts(modelRes.variants.uncalibrated.testProbs, testLabels, costFP, costFN),
    [modelRes, testLabels, costFP, costFN]
  );

  const calSweep = useMemo(
    () =>
      sweepDecisionCosts(modelRes.variants[activeCalMethod].testProbs, testLabels, costFP, costFN),
    [modelRes, activeCalMethod, testLabels, costFP, costFN]
  );

  const costDiffPer1k = (rawOutcome.avgCostPerCase - calOutcome.avgCostPerCase) * 1000;
  const rawForecastErrPct =
    rawOutcome.totalCost > 0
      ? (Math.abs(rawOutcome.expectedCostAtScore - rawOutcome.totalCost) / rawOutcome.totalCost) *
        100
      : 0;
  const calForecastErrPct =
    calOutcome.totalCost > 0
      ? (Math.abs(calOutcome.expectedCostAtScore - calOutcome.totalCost) / calOutcome.totalCost) *
        100
      : 0;

  // Individual Case Live Inference
  const trueScenarioProb = useMemo(
    () => computeTrueProbability(meta.id, featureValues),
    [meta.id, featureValues]
  );

  const scenarioScores = useMemo(() => {
    return MODEL_ORDER.map((mId) => {
      const m = run.models[mId];
      const raw = m.model.predictProbaSingle(featureValues);
      const platt = m.variants.platt.calibrator.transformSingle(raw);
      const isotonic = m.variants.isotonic.calibrator.transformSingle(raw);
      const temperature = m.variants.temperature.calibrator.transformSingle(raw);
      const activeCal = m.variants[activeCalMethod].calibrator.transformSingle(raw);
      return {
        modelId: mId,
        name: m.model.shortName,
        raw,
        platt,
        isotonic,
        temperature,
        activeCal,
        rawAction: raw >= bayesThreshold,
        calAction: activeCal >= bayesThreshold,
      };
    });
  }, [run.models, featureValues, activeCalMethod, bayesThreshold]);

  const loadBorderlineTestCase = () => {
    // Pick a test case where raw and calibrated probabilities diverge near the threshold
    let bestIdx = 0;
    let bestScore = -1;
    const rawProbs = modelRes.variants.uncalibrated.testProbs;
    const calProbs = modelRes.variants[activeCalMethod].testProbs;
    for (let i = 0; i < run.splits.test.length; i++) {
      const diff = Math.abs(rawProbs[i] - calProbs[i]);
      const nearThresh = 1 / (0.1 + Math.abs(calProbs[i] - bayesThreshold));
      const score = diff * nearThresh;
      if (score > bestScore) {
        bestScore = score;
        bestIdx = i;
      }
    }
    const sample = run.splits.test[bestIdx];
    setFeatureValues([...sample.features]);
    setLoadedCaseLabel(
      `Test Case #${sample.id} (Actual: ${sample.label === 1 ? meta.positiveLabel : meta.negativeLabel})`
    );
  };

  const loadHighRiskTestCase = () => {
    const calProbs = modelRes.variants[activeCalMethod].testProbs;
    const candidates = run.splits.test
      .map((s, idx) => ({ s, p: calProbs[idx] }))
      .filter((item) => item.p >= 0.45 && item.p <= 0.85);
    const chosen =
      candidates.length > 0
        ? candidates[Math.floor(candidates.length / 2)].s
        : run.splits.test[0];
    setFeatureValues([...chosen.features]);
    setLoadedCaseLabel(
      `Test Case #${chosen.id} (Actual: ${chosen.label === 1 ? meta.positiveLabel : meta.negativeLabel})`
    );
  };

  // Threshold Cost Sweep Chart Geometry
  const cw = 620;
  const ch = 240;
  const cPad = { top: 18, right: 20, bottom: 38, left: 60 };
  const cPlotW = cw - cPad.left - cPad.right;
  const cPlotH = ch - cPad.top - cPad.bottom;
  const maxAvgCost = Math.max(
    1,
    ...rawSweep.map((d) => d.avgCost),
    ...calSweep.map((d) => d.avgCost)
  );
  const cx = (t: number) => cPad.left + t * cPlotW;
  const cy = (cost: number) => cPad.top + (1 - cost / (maxAvgCost * 1.08)) * cPlotH;

  return (
    <div className="space-y-6">
      {/* Section 1: Bayes-Optimal Cost Matrix & Threshold Simulator */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Bayes-Optimal Risk Threshold Simulator
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              When action costs are asymmetric, the optimal decision rule acts whenever P(y=1|x) ≥ t* = C_FP / (C_FP + C_FN). Mis-calibrated scores distort both threshold decisions and financial risk budgets.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setCostFP(meta.defaultCostFP);
                setCostFN(meta.defaultCostFN);
              }}
              className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Domain Default
            </button>
            <button
              type="button"
              onClick={() => {
                setCostFP(150);
                setCostFN(150);
              }}
              className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Symmetric (t* = 0.50)
            </button>
            <button
              type="button"
              onClick={() => {
                setCostFP(120);
                setCostFN(480);
              }}
              className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              4:1 Asymmetric (t* = 0.20)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-5">
          {/* Cost Matrix Controls */}
          <div className="lg:col-span-4 space-y-5">
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <label htmlFor="cost-fp-slider" className="font-medium text-slate-700">
                  {meta.fpLabel}
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {meta.costUnit}
                  {costFP.toLocaleString()}
                </span>
              </div>
              <input
                id="cost-fp-slider"
                type="range"
                min={10}
                max={1000}
                step={5}
                value={costFP}
                onChange={(e) => setCostFP(Number(e.target.value))}
                className="w-full precision-slider"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <label htmlFor="cost-fn-slider" className="font-medium text-slate-700">
                  {meta.fnLabel}
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  {meta.costUnit}
                  {costFN.toLocaleString()}
                </span>
              </div>
              <input
                id="cost-fn-slider"
                type="range"
                min={50}
                max={6000}
                step={25}
                value={costFN}
                onChange={(e) => setCostFN(Number(e.target.value))}
                className="w-full precision-slider"
              />
            </div>

            {/* Derived Bayes Optimal Threshold Readout */}
            <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
              <div className="text-xs text-slate-500">Bayes-Optimal Threshold t*</div>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-mono tabular-nums font-semibold text-blue-700">
                  {(bayesThreshold * 100).toFixed(1)}%
                </span>
                <span className="text-xs font-mono tabular-nums text-slate-500">
                  = {costFP} / ({costFP} + {costFN})
                </span>
              </div>
              <p className="text-xs text-slate-600 mt-2 leading-relaxed">
                Action &ldquo;{meta.actionLabel}&rdquo; is mathematically cost-effective whenever a
                case&apos;s true risk exceeds {(bayesThreshold * 100).toFixed(1)}%.
              </p>
            </div>

            {/* Realized Cost & Budget Forecast Accuracy Comparison */}
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="p-3 border border-slate-200 rounded-md">
                <span className="text-slate-500 block">Cost / 1k Cases (Raw)</span>
                <span className="mt-1 block font-mono tabular-nums text-base font-semibold text-slate-900">
                  {meta.costUnit}
                  {Math.round(rawOutcome.avgCostPerCase * 1000).toLocaleString()}
                </span>
                <span className="text-[11px] text-rose-700 font-mono tabular-nums">
                  Budget err: {rawForecastErrPct.toFixed(1)}%
                </span>
              </div>
              <div className="p-3 border border-blue-200 bg-blue-50/40 rounded-md">
                <span className="text-slate-600 block">
                  Cost / 1k ({modelRes.variants[activeCalMethod].calibrator.shortName})
                </span>
                <span className="mt-1 block font-mono tabular-nums text-base font-semibold text-slate-900">
                  {meta.costUnit}
                  {Math.round(calOutcome.avgCostPerCase * 1000).toLocaleString()}
                </span>
                <span className="text-[11px] text-emerald-700 font-mono tabular-nums">
                  Budget err: {calForecastErrPct.toFixed(1)}%
                </span>
              </div>
            </div>
          </div>

          {/* Threshold Cost Sweep Plot */}
          <div className="lg:col-span-8 flex flex-col justify-between">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
                <span className="text-xs font-semibold text-slate-900">
                  Realized Average Cost per Case Across Decision Thresholds ({modelRes.model.shortName})
                </span>
                <div className="flex items-center gap-4 text-xs text-slate-600">
                  <span className="flex items-center gap-1.5">
                    <span className="inline-block w-4 h-0.5 bg-rose-600" />
                    Uncalibrated
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="inline-block w-4 h-0.5 bg-blue-700" />
                    {modelRes.variants[activeCalMethod].calibrator.shortName}
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="inline-block w-3 h-0.5 border-t border-dashed border-slate-900" />
                    Bayes t*
                  </span>
                </div>
              </div>

              <svg
                viewBox={`0 0 ${cw} ${ch}`}
                className="w-full h-auto block select-none"
                role="img"
                aria-label="Average decision cost across probability thresholds comparing uncalibrated and calibrated models"
              >
                <rect
                  x={cPad.left}
                  y={cPad.top}
                  width={cPlotW}
                  height={cPlotH}
                  fill="#fcfdfe"
                  stroke="#e2e8f0"
                />

                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const yVal = f * maxAvgCost * 1.08;
                  const yPos = cPad.top + (1 - f) * cPlotH;
                  return (
                    <g key={f}>
                      <line
                        x1={cPad.left}
                        y1={yPos}
                        x2={cPad.left + cPlotW}
                        y2={yPos}
                        stroke="#e2e8f0"
                      />
                      <text
                        x={cPad.left - 8}
                        y={yPos + 3}
                        textAnchor="end"
                        className="fill-slate-500 text-[10px] font-mono tabular-nums"
                      >
                        {meta.costUnit}
                        {yVal.toFixed(0)}
                      </text>
                    </g>
                  );
                })}

                {[0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => (
                  <g key={t}>
                    <line
                      x1={cx(t)}
                      y1={cPad.top}
                      x2={cx(t)}
                      y2={cPad.top + cPlotH}
                      stroke="#e2e8f0"
                    />
                    <text
                      x={cx(t)}
                      y={cPad.top + cPlotH + 15}
                      textAnchor="middle"
                      className="fill-slate-500 text-[10px] font-mono tabular-nums"
                    >
                      {(t * 100).toFixed(0)}%
                    </text>
                  </g>
                ))}

                {/* Bayes threshold vertical line */}
                <line
                  x1={cx(bayesThreshold)}
                  y1={cPad.top}
                  x2={cx(bayesThreshold)}
                  y2={cPad.top + cPlotH}
                  stroke="#0f172a"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                />
                <text
                  x={Math.min(cPad.left + cPlotW - 44, cx(bayesThreshold) + 6)}
                  y={cPad.top + 13}
                  className="fill-slate-900 text-[10px] font-mono font-semibold"
                >
                  t* = {(bayesThreshold * 100).toFixed(1)}%
                </text>

                {/* Uncalibrated cost curve */}
                <path
                  d={rawSweep
                    .map(
                      (pt, idx) =>
                        `${idx === 0 ? 'M' : 'L'} ${cx(pt.threshold).toFixed(1)} ${cy(
                          pt.avgCost
                        ).toFixed(1)}`
                    )
                    .join(' ')}
                  fill="none"
                  stroke="#dc2626"
                  strokeWidth={1.8}
                  strokeDasharray="5 3"
                />

                {/* Calibrated cost curve */}
                <path
                  d={calSweep
                    .map(
                      (pt, idx) =>
                        `${idx === 0 ? 'M' : 'L'} ${cx(pt.threshold).toFixed(1)} ${cy(
                          pt.avgCost
                        ).toFixed(1)}`
                    )
                    .join(' ')}
                  fill="none"
                  stroke="#1d4ed8"
                  strokeWidth={2.4}
                />

                {/* Highlight points at t* */}
                <circle
                  cx={cx(bayesThreshold)}
                  cy={cy(rawOutcome.avgCostPerCase)}
                  r={4.2}
                  fill="#ffffff"
                  stroke="#dc2626"
                  strokeWidth={2}
                />
                <circle
                  cx={cx(bayesThreshold)}
                  cy={cy(calOutcome.avgCostPerCase)}
                  r={4.2}
                  fill="#1d4ed8"
                  stroke="#ffffff"
                  strokeWidth={1.5}
                />

                <text
                  x={cPad.left + cPlotW / 2}
                  y={ch - 4}
                  textAnchor="middle"
                  className="fill-slate-600 text-[10px] font-medium"
                >
                  Operating Probability Threshold
                </text>
              </svg>
            </div>

            <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="text-slate-600">
                At Bayes threshold <span className="font-mono font-semibold text-slate-900">t* = {(bayesThreshold * 100).toFixed(1)}%</span>:
                Calibrated model flags{' '}
                <span className="font-mono font-semibold text-slate-900">
                  {(calOutcome.flaggedRate * 100).toFixed(1)}%
                </span>{' '}
                (recall {(calOutcome.recall * 100).toFixed(1)}%, precision{' '}
                {(calOutcome.precision * 100).toFixed(1)}%) vs. raw flagging{' '}
                <span className="font-mono font-semibold text-slate-900">
                  {(rawOutcome.flaggedRate * 100).toFixed(1)}%
                </span>
                .
              </div>
              <div
                className={`font-mono tabular-nums font-semibold ${
                  costDiffPer1k >= 0 ? 'text-emerald-700' : 'text-amber-700'
                }`}
              >
                {costDiffPer1k >= 0
                  ? `Saves ${meta.costUnit}${Math.round(costDiffPer1k).toLocaleString()} / 1k cases`
                  : `Delta ${meta.costUnit}${Math.round(Math.abs(costDiffPer1k)).toLocaleString()} / 1k cases`}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Section 2: Individual Instance Probability Scorer */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Interactive Instance Risk Scorer
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Adjust feature values or load a held-out test instance to inspect how raw scores shift under Platt, Isotonic, and Temperature calibration · {loadedCaseLabel}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={loadBorderlineTestCase}
              className="px-3 py-1.5 text-xs font-medium text-blue-800 bg-blue-50 border border-blue-200 hover:bg-blue-100 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Load Divergent Test Case
            </button>
            <button
              type="button"
              onClick={loadHighRiskTestCase}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              Load High-Risk Case
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-5">
          {/* Feature Sliders */}
          <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-4">
            {meta.features.map((feat, idx) => (
              <div key={feat.key}>
                <div className="flex items-center justify-between text-xs mb-1">
                  <label htmlFor={`feat-${feat.key}`} className="font-medium text-slate-700">
                    {feat.label}
                  </label>
                  <span className="font-mono tabular-nums text-slate-900 font-medium">
                    {featureValues[idx]}{' '}
                    <span className="text-slate-400 font-normal">{feat.unit}</span>
                  </span>
                </div>
                <input
                  id={`feat-${feat.key}`}
                  type="range"
                  min={feat.min}
                  max={feat.max}
                  step={feat.step}
                  value={featureValues[idx]}
                  onChange={(e) => {
                    const next = [...featureValues];
                    next[idx] = Number(e.target.value);
                    setFeatureValues(next);
                    setLoadedCaseLabel('Custom scenario');
                  }}
                  className="w-full precision-slider"
                />
              </div>
            ))}
          </div>

          {/* Per-Model Probability Output Comparison */}
          <div className="lg:col-span-7 flex flex-col justify-between space-y-4">
            <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md flex flex-wrap items-center justify-between gap-2">
              <div>
                <div className="text-xs text-slate-500">
                  Latent Data-Generating Risk (Ground Truth Reference)
                </div>
                <div className="text-xs text-slate-600 mt-0.5">
                  True conditional probability P({meta.positiveLabel} | X) for this profile
                </div>
              </div>
              <div className="font-mono tabular-nums text-xl font-semibold text-slate-900">
                {(trueScenarioProb * 100).toFixed(1)}%
              </div>
            </div>

            <div className="overflow-x-auto border border-slate-200 rounded-md">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-[11px] font-medium text-slate-500">
                    <th className="py-2.5 px-3">Classifier</th>
                    <th className="py-2.5 px-3 text-right">Raw</th>
                    <th className="py-2.5 px-3 text-right">Platt</th>
                    <th className="py-2.5 px-3 text-right">Isotonic</th>
                    <th className="py-2.5 px-3 text-right">Temp.</th>
                    <th className="py-2.5 px-3 text-right">Decision @ t*</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {scenarioScores.map((row) => {
                    const decisionFlipped = row.rawAction !== row.calAction;
                    return (
                      <tr
                        key={row.modelId}
                        className={row.modelId === selectedModel ? 'bg-blue-50/50' : ''}
                      >
                        <td className="py-2.5 px-3 font-medium text-slate-900 whitespace-nowrap">
                          {row.name}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-rose-700">
                          {(row.raw * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-medium text-blue-700">
                          {(row.platt * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums font-medium text-emerald-700">
                          {(row.isotonic * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-amber-700">
                          {(row.temperature * 100).toFixed(1)}%
                        </td>
                        <td className="py-2.5 px-3 text-right whitespace-nowrap">
                          <span
                            className={
                              row.calAction
                                ? 'font-semibold text-blue-800'
                                : 'text-slate-500 font-medium'
                            }
                          >
                            {row.calAction ? meta.actionLabel : 'No Action'}
                          </span>
                          {decisionFlipped && (
                            <span className="block text-[10px] text-amber-700 font-medium">
                              Flipped from raw score
                            </span>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Visual probability bar comparison for the active model */}
            {(() => {
              const focus = scenarioScores.find((s) => s.modelId === selectedModel) ?? scenarioScores[0];
              const bars = [
                { label: 'Uncalibrated (Raw)', val: focus.raw, color: 'bg-rose-500' },
                { label: 'Platt Scaling', val: focus.platt, color: 'bg-blue-600' },
                { label: 'Isotonic Regression', val: focus.isotonic, color: 'bg-emerald-600' },
                { label: 'Temperature Scaling', val: focus.temperature, color: 'bg-amber-500' },
              ];
              return (
                <div className="space-y-2.5 pt-1">
                  <div className="flex items-center justify-between text-xs text-slate-600">
                    <span className="font-medium text-slate-900">
                      Probability Scale — {run.models[selectedModel].model.name}
                    </span>
                    <span className="font-mono tabular-nums text-[11px] text-slate-500">
                      Vertical line: Bayes t* ({(bayesThreshold * 100).toFixed(1)}%)
                    </span>
                  </div>
                  {bars.map((b) => (
                    <div key={b.label} className="grid grid-cols-12 items-center gap-3 text-xs">
                      <span className="col-span-4 text-slate-600 truncate">{b.label}</span>
                      <div className="col-span-6 relative h-3 bg-slate-100 rounded-xs overflow-hidden">
                        <div
                          className={`h-full ${b.color} transition-transform duration-150`}
                          style={{ width: `${Math.max(1, b.val * 100)}%` }}
                        />
                        <div
                          className="absolute top-0 bottom-0 w-0.5 bg-slate-900"
                          style={{ left: `${bayesThreshold * 100}%` }}
                          aria-hidden="true"
                        />
                      </div>
                      <span className="col-span-2 text-right font-mono tabular-nums font-medium text-slate-900">
                        {(b.val * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              );
            })()}
          </div>
        </div>
      </div>
    </div>
  );
};
