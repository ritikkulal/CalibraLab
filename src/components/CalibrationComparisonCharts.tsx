import React, { useState } from 'react';
import { CALIBRATION_ORDER } from '../ml/pipeline';
import { CalibrationMethodId, ExperimentRunResult, ModelId } from '../ml/types';

interface CalibrationComparisonChartsProps {
  run: ExperimentRunResult;
  selectedModel: ModelId;
  selectedMethod: CalibrationMethodId;
}

export const CalibrationComparisonCharts: React.FC<CalibrationComparisonChartsProps> = ({
  run,
  selectedModel,
  selectedMethod,
}) => {
  const [probeRaw, setProbeRaw] = useState<number | null>(null);
  const modelRes = run.models[selectedModel];
  const rawVariant = modelRes.variants.uncalibrated;
  const activeMethod: CalibrationMethodId =
    selectedMethod === 'uncalibrated' ? modelRes.bestMethodByEce : selectedMethod;
  const calVariant = modelRes.variants[activeMethod];

  // Transfer Curve geometry
  const tw = 440;
  const th = 270;
  const tPad = { top: 18, right: 20, bottom: 38, left: 48 };
  const tPlotW = tw - tPad.left - tPad.right;
  const tPlotH = th - tPad.top - tPad.bottom;
  const tx = (v: number) => tPad.left + v * tPlotW;
  const ty = (v: number) => tPad.top + (1 - v) * tPlotH;

  const transferSeries: Array<{
    id: CalibrationMethodId;
    label: string;
    color: string;
    dash?: string;
    pts: Array<{ raw: number; calibrated: number }>;
  }> = [
    {
      id: 'platt',
      label: 'Platt Scaling',
      color: '#1d4ed8',
      pts: modelRes.variants.platt.calibrator.transferCurve,
    },
    {
      id: 'isotonic',
      label: 'Isotonic (PAVA)',
      color: '#059669',
      pts: modelRes.variants.isotonic.calibrator.transferCurve,
    },
    {
      id: 'temperature',
      label: 'Temp. Scaling',
      color: '#d97706',
      dash: '4 3',
      pts: modelRes.variants.temperature.calibrator.transferCurve,
    },
  ];

  // Bin-by-Bin Gap Comparison geometry
  const gw = 440;
  const gh = 270;
  const gPad = { top: 18, right: 16, bottom: 38, left: 48 };
  const gPlotW = gw - gPad.left - gPad.right;
  const gPlotH = gh - gPad.top - gPad.bottom;

  const numBins = Math.max(rawVariant.metrics.bins.length, calVariant.metrics.bins.length);
  const maxGap = Math.max(
    0.15,
    ...rawVariant.metrics.bins.map((b) => b.absGap),
    ...calVariant.metrics.bins.map((b) => b.absGap)
  );
  const yGapMax = Math.ceil(maxGap * 20) / 20;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
      {/* Visual 1: Calibration Transfer Curve (Raw -> Calibrated Mapping) */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-start justify-between gap-4 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Calibration Mapping Function (Raw → Calibrated)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              How {modelRes.model.shortName} raw scores are remapped by each calibrator
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-500 shrink-0">
            Hover to probe
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 mb-3">
          {transferSeries.map((s) => (
            <div key={s.id} className="flex items-center gap-1.5">
              <svg width="16" height="8" aria-hidden="true">
                <line
                  x1="0"
                  y1="4"
                  x2="16"
                  y2="4"
                  stroke={s.color}
                  strokeWidth={2}
                  strokeDasharray={s.dash}
                />
              </svg>
              <span>{s.label}</span>
            </div>
          ))}
        </div>

        <svg
          viewBox={`0 0 ${tw} ${th}`}
          className="w-full h-auto block cursor-crosshair select-none"
          role="img"
          aria-label="Calibration transfer curve mapping raw probabilities to calibrated probabilities"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * tw;
            const p = Math.max(0, Math.min(1, (relX - tPad.left) / tPlotW));
            setProbeRaw(p);
          }}
          onMouseLeave={() => setProbeRaw(null)}
        >
          <rect
            x={tPad.left}
            y={tPad.top}
            width={tPlotW}
            height={tPlotH}
            fill="#fcfdfe"
            stroke="#e2e8f0"
          />

          {[0, 0.25, 0.5, 0.75, 1].map((v) => (
            <g key={v}>
              <line x1={tx(v)} y1={tPad.top} x2={tx(v)} y2={tPad.top + tPlotH} stroke="#e2e8f0" />
              <line x1={tPad.left} y1={ty(v)} x2={tPad.left + tPlotW} y2={ty(v)} stroke="#e2e8f0" />
              <text
                x={tx(v)}
                y={tPad.top + tPlotH + 15}
                textAnchor="middle"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                {v.toFixed(2)}
              </text>
              <text
                x={tPad.left - 8}
                y={ty(v) + 3}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                {v.toFixed(2)}
              </text>
            </g>
          ))}

          {/* Identity line */}
          <line
            x1={tx(0)}
            y1={ty(0)}
            x2={tx(1)}
            y2={ty(1)}
            stroke="#94a3b8"
            strokeWidth={1.25}
            strokeDasharray="4 4"
          />

          {/* Curves */}
          {transferSeries.map((s) => {
            const d = s.pts
              .map(
                (pt, i) =>
                  `${i === 0 ? 'M' : 'L'} ${tx(pt.raw).toFixed(1)} ${ty(pt.calibrated).toFixed(1)}`
              )
              .join(' ');
            return (
              <path
                key={s.id}
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={s.id === activeMethod ? 2.4 : 1.6}
                strokeDasharray={s.dash}
                opacity={s.id === activeMethod ? 1 : 0.75}
              />
            );
          })}

          {/* Crosshair probe */}
          {probeRaw !== null && (
            <g>
              <line
                x1={tx(probeRaw)}
                y1={tPad.top}
                x2={tx(probeRaw)}
                y2={tPad.top + tPlotH}
                stroke="#475569"
                strokeWidth={1}
                strokeDasharray="3 2"
              />
              {transferSeries.map((s) => {
                const mapped = modelRes.variants[s.id].calibrator.transformSingle(probeRaw);
                return (
                  <circle
                    key={`p-${s.id}`}
                    cx={tx(probeRaw)}
                    cy={ty(mapped)}
                    r={3.5}
                    fill={s.color}
                    stroke="#ffffff"
                    strokeWidth={1.5}
                  />
                );
              })}
            </g>
          )}

          <text
            x={tPad.left + tPlotW / 2}
            y={th - 4}
            textAnchor="middle"
            className="fill-slate-600 text-[10px] font-medium"
          >
            Uncalibrated Model Probability
          </text>
          <text
            x={13}
            y={tPad.top + tPlotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 13 ${tPad.top + tPlotH / 2})`}
            className="fill-slate-600 text-[10px] font-medium"
          >
            Calibrated Probability
          </text>
        </svg>

        <div className="mt-3 pt-2.5 border-t border-slate-100 text-xs font-mono tabular-nums text-slate-600 flex flex-wrap items-center justify-between gap-2">
          {probeRaw !== null ? (
            <>
              <span className="text-slate-900 font-semibold">
                Raw {(probeRaw * 100).toFixed(1)}% →
              </span>
              <span className="text-blue-700">
                Platt {(modelRes.variants.platt.calibrator.transformSingle(probeRaw) * 100).toFixed(1)}%
              </span>
              <span className="text-emerald-700">
                Isotonic{' '}
                {(modelRes.variants.isotonic.calibrator.transformSingle(probeRaw) * 100).toFixed(1)}%
              </span>
              <span className="text-amber-700">
                Temp{' '}
                {(modelRes.variants.temperature.calibrator.transformSingle(probeRaw) * 100).toFixed(1)}%
              </span>
            </>
          ) : (
            <span className="text-slate-500">
              Fitted {calVariant.calibrator.shortName}: {calVariant.calibrator.paramsDescription}
            </span>
          )}
        </div>
      </div>

      {/* Visual 2: Bin-by-Bin Calibration Gap Comparison (Before vs. After) */}
      <div className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex items-start justify-between gap-4 mb-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Bin-by-Bin Calibration Error (Before vs. After)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Absolute gap |Predicted − Empirical| per bin: Uncalibrated vs.{' '}
              {calVariant.calibrator.shortName}
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-emerald-700 font-medium shrink-0">
            ECE {calVariant.eceReductionPct >= 0 ? '↓' : '↑'}{' '}
            {Math.abs(calVariant.eceReductionPct).toFixed(1)}%
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-4 text-xs text-slate-600 mb-3">
          <div className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-2.5 bg-rose-500/75 border border-rose-700" />
            <span>Uncalibrated (ECE {rawVariant.metrics.ece.toFixed(4)})</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="inline-block w-3 h-2.5 bg-blue-600 border border-blue-800" />
            <span>
              {calVariant.calibrator.shortName} (ECE {calVariant.metrics.ece.toFixed(4)})
            </span>
          </div>
        </div>

        <svg
          viewBox={`0 0 ${gw} ${gh}`}
          className="w-full h-auto block select-none"
          role="img"
          aria-label="Grouped bar chart comparing bin calibration errors before and after calibration"
        >
          <rect
            x={gPad.left}
            y={gPad.top}
            width={gPlotW}
            height={gPlotH}
            fill="#fcfdfe"
            stroke="#e2e8f0"
          />

          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const val = frac * yGapMax;
            const y = gPad.top + (1 - frac) * gPlotH;
            return (
              <g key={frac}>
                <line x1={gPad.left} y1={y} x2={gPad.left + gPlotW} y2={y} stroke="#e2e8f0" />
                <text
                  x={gPad.left - 8}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {(val * 100).toFixed(0)}%
                </text>
              </g>
            );
          })}

          {Array.from({ length: numBins }, (_, i) => {
            const rawBin = rawVariant.metrics.bins[i];
            const calBin = calVariant.metrics.bins[i];
            const slotW = gPlotW / numBins;
            const xBase = gPad.left + i * slotW;
            const barW = Math.max(4, slotW * 0.34);

            const rawH = rawBin && rawBin.count > 0 ? (rawBin.absGap / yGapMax) * gPlotH : 0;
            const calH = calBin && calBin.count > 0 ? (calBin.absGap / yGapMax) * gPlotH : 0;

            return (
              <g key={i}>
                <rect
                  x={xBase + slotW * 0.14}
                  y={gPad.top + gPlotH - rawH}
                  width={barW}
                  height={rawH}
                  fill="#f43f5e"
                  opacity={0.78}
                />
                <rect
                  x={xBase + slotW * 0.14 + barW + 2}
                  y={gPad.top + gPlotH - calH}
                  width={barW}
                  height={calH}
                  fill="#1d4ed8"
                  opacity={0.92}
                />
                <text
                  x={xBase + slotW / 2}
                  y={gPad.top + gPlotH + 15}
                  textAnchor="middle"
                  className="fill-slate-500 text-[9px] font-mono tabular-nums"
                >
                  B{i + 1}
                </text>
              </g>
            );
          })}

          <text
            x={gPad.left + gPlotW / 2}
            y={gh - 4}
            textAnchor="middle"
            className="fill-slate-600 text-[10px] font-medium"
          >
            Reliability Bin Index ({run.config.binningStrategy === 'uniform' ? 'Uniform Width' : 'Equal-Mass Quantiles'})
          </text>
          <text
            x={13}
            y={gPad.top + gPlotH / 2}
            textAnchor="middle"
            transform={`rotate(-90 13 ${gPad.top + gPlotH / 2})`}
            className="fill-slate-600 text-[10px] font-medium"
          >
            |Calibration Gap|
          </text>
        </svg>

        {/* Brier Decomposition Footer Strip */}
        <div className="mt-3 pt-2.5 border-t border-slate-100 grid grid-cols-3 gap-2 text-xs font-mono tabular-nums">
          <div>
            <span className="text-slate-500 block font-sans text-[11px]">Brier Reliability (↓)</span>
            <span className="text-slate-900 font-semibold">
              {rawVariant.metrics.brierDecomposition.reliability.toFixed(4)} →{' '}
              <span className="text-emerald-700">
                {calVariant.metrics.brierDecomposition.reliability.toFixed(4)}
              </span>
            </span>
          </div>
          <div>
            <span className="text-slate-500 block font-sans text-[11px]">Brier Resolution (↑)</span>
            <span className="text-slate-900 font-semibold">
              {calVariant.metrics.brierDecomposition.resolution.toFixed(4)}
            </span>
          </div>
          <div>
            <span className="text-slate-500 block font-sans text-[11px]">Max Error MCE (↓)</span>
            <span className="text-slate-900 font-semibold">
              {rawVariant.metrics.mce.toFixed(3)} →{' '}
              <span className="text-blue-700">{calVariant.metrics.mce.toFixed(3)}</span>
            </span>
          </div>
        </div>
      </div>

      {/* Visual 3: Calibrator Summary Strip across all 4 variants for the active model */}
      <div className="xl:col-span-2 bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Murphy Brier Score Decomposition — {modelRes.model.name}
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Brier Score = Reliability (calibration error, lower is better) − Resolution (sharpness, higher is better) + Uncertainty ({rawVariant.metrics.brierDecomposition.uncertainty.toFixed(4)})
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {CALIBRATION_ORDER.map((methodId) => {
            const v = modelRes.variants[methodId];
            const dec = v.metrics.brierDecomposition;
            const isBest = methodId === modelRes.bestMethodByEce;
            const relWidth = Math.min(100, (dec.reliability / Math.max(0.03, rawVariant.metrics.brierDecomposition.reliability * 1.3)) * 100);
            const resWidth = Math.min(100, (dec.resolution / Math.max(0.05, dec.uncertainty)) * 100);

            return (
              <div
                key={methodId}
                className={`p-3.5 rounded-md border ${
                  isBest ? 'border-blue-300 bg-blue-50/40' : 'border-slate-200 bg-slate-50/50'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-900">
                    {v.calibrator.shortName}
                  </span>
                  {isBest && (
                    <span className="text-[11px] font-medium text-blue-700">Lowest ECE</span>
                  )}
                </div>
                <div className="mt-2 font-mono tabular-nums text-lg font-semibold text-slate-900">
                  {v.metrics.brierScore.toFixed(4)}
                  <span className="text-[11px] font-normal text-slate-500 ml-1">Brier</span>
                </div>

                <div className="mt-3 space-y-2 text-[11px]">
                  <div>
                    <div className="flex justify-between text-slate-600 mb-0.5">
                      <span>Reliability (error)</span>
                      <span className="font-mono tabular-nums">{dec.reliability.toFixed(4)}</span>
                    </div>
                    <div className="h-1.5 bg-slate-200 rounded-xs overflow-hidden">
                      <div
                        className="h-full bg-rose-500"
                        style={{ width: `${Math.max(4, relWidth)}%` }}
                      />
                    </div>
                  </div>
                  <div>
                    <div className="flex justify-between text-slate-600 mb-0.5">
                      <span>Resolution (signal)</span>
                      <span className="font-mono tabular-nums">{dec.resolution.toFixed(4)}</span>
                    </div>
                    <div className="h-1.5 bg-slate-200 rounded-xs overflow-hidden">
                      <div
                        className="h-full bg-emerald-600"
                        style={{ width: `${Math.max(4, resWidth)}%` }}
                      />
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
