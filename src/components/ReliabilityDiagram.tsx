import React, { useMemo, useState } from 'react';
import { CALIBRATION_ORDER, MODEL_ORDER } from '../ml/pipeline';
import {
  CalibrationMethodId,
  ExperimentRunResult,
  ModelId,
  ReliabilityBin,
} from '../ml/types';

interface ReliabilityDiagramProps {
  run: ExperimentRunResult;
  selectedModel: ModelId;
  selectedMethod: CalibrationMethodId;
  onSelectModel: (modelId: ModelId) => void;
  onSelectMethod: (methodId: CalibrationMethodId) => void;
}

type CompareMode = 'calibrators' | 'models';

interface SeriesStyle {
  id: string;
  label: string;
  color: string;
  dashArray?: string;
  marker: 'circle' | 'square' | 'diamond' | 'triangle';
  ece: number;
  bins: ReliabilityBin[];
  histogram: Array<{ lower: number; upper: number; count: number; fraction: number }>;
  isHighlighted: boolean;
}

const CALIBRATOR_COLORS: Record<
  CalibrationMethodId,
  { color: string; dashArray?: string; marker: SeriesStyle['marker'] }
> = {
  uncalibrated: { color: '#dc2626', dashArray: '5 4', marker: 'circle' },
  platt: { color: '#1d4ed8', marker: 'square' },
  isotonic: { color: '#059669', marker: 'diamond' },
  temperature: { color: '#d97706', dashArray: '2 3', marker: 'triangle' },
};

const MODEL_COLORS: Record<
  ModelId,
  { color: string; dashArray?: string; marker: SeriesStyle['marker'] }
> = {
  logistic: { color: '#0f766e', dashArray: '5 4', marker: 'circle' },
  random_forest: { color: '#d97706', marker: 'square' },
  gbdt: { color: '#1d4ed8', marker: 'diamond' },
};

function renderMarker(
  shape: SeriesStyle['marker'],
  cx: number,
  cy: number,
  size: number,
  color: string,
  filled: boolean
) {
  const fill = filled ? color : '#ffffff';
  const strokeWidth = filled ? 1.5 : 2;
  if (shape === 'square') {
    const h = size;
    return (
      <rect
        x={cx - h}
        y={cy - h}
        width={h * 2}
        height={h * 2}
        fill={fill}
        stroke={color}
        strokeWidth={strokeWidth}
      />
    );
  }
  if (shape === 'diamond') {
    const d = size * 1.25;
    return (
      <polygon
        points={`${cx},${cy - d} ${cx + d},${cy} ${cx},${cy + d} ${cx - d},${cy}`}
        fill={fill}
        stroke={color}
        strokeWidth={strokeWidth}
      />
    );
  }
  if (shape === 'triangle') {
    const r = size * 1.25;
    return (
      <polygon
        points={`${cx},${cy - r} ${cx + r},${cy + r * 0.85} ${cx - r},${cy + r * 0.85}`}
        fill={fill}
        stroke={color}
        strokeWidth={strokeWidth}
      />
    );
  }
  return <circle cx={cx} cy={cy} r={size} fill={fill} stroke={color} strokeWidth={strokeWidth} />;
}

export const ReliabilityDiagram: React.FC<ReliabilityDiagramProps> = ({
  run,
  selectedModel,
  selectedMethod,
  onSelectModel,
  onSelectMethod,
}) => {
  const [compareMode, setCompareMode] = useState<CompareMode>('calibrators');
  const [showGapShading, setShowGapShading] = useState<boolean>(true);
  const [hoveredBinIndex, setHoveredBinIndex] = useState<number | null>(null);

  const seriesList: SeriesStyle[] = useMemo(() => {
    if (compareMode === 'calibrators') {
      const modelRes = run.models[selectedModel];
      return CALIBRATION_ORDER.map((methodId) => {
        const variant = modelRes.variants[methodId];
        const style = CALIBRATOR_COLORS[methodId];
        return {
          id: methodId,
          label: variant.calibrator.shortName,
          color: style.color,
          dashArray: style.dashArray,
          marker: style.marker,
          ece: variant.metrics.ece,
          bins: variant.metrics.bins,
          histogram: variant.metrics.histogram,
          isHighlighted: methodId === selectedMethod || methodId === 'uncalibrated',
        };
      });
    }

    return MODEL_ORDER.map((modelId) => {
      const modelRes = run.models[modelId];
      const variant = modelRes.variants[selectedMethod];
      const style = MODEL_COLORS[modelId];
      return {
        id: modelId,
        label: modelRes.model.shortName,
        color: style.color,
        dashArray: style.dashArray,
        marker: style.marker,
        ece: variant.metrics.ece,
        bins: variant.metrics.bins,
        histogram: variant.metrics.histogram,
        isHighlighted: modelId === selectedModel,
      };
    });
  }, [run, compareMode, selectedModel, selectedMethod]);

  const focusSeries = useMemo(() => {
    const targetId = compareMode === 'calibrators' ? selectedMethod : selectedModel;
    return seriesList.find((s) => s.id === targetId) ?? seriesList[0];
  }, [seriesList, compareMode, selectedMethod, selectedModel]);

  const uncalibratedSeries = useMemo(() => {
    if (compareMode === 'calibrators') {
      return seriesList.find((s) => s.id === 'uncalibrated') ?? null;
    }
    return null;
  }, [seriesList, compareMode]);

  // SVG Layout Geometry
  const width = 680;
  const mainHeight = 360;
  const histHeight = 112;
  const pad = { top: 20, right: 24, bottom: 40, left: 56 };
  const plotW = width - pad.left - pad.right;
  const plotH = mainHeight - pad.top - pad.bottom;

  const histPad = { top: 10, right: 24, bottom: 32, left: 56 };
  const histPlotH = histHeight - histPad.top - histPad.bottom;

  const xScale = (p: number) => pad.left + Math.max(0, Math.min(1, p)) * plotW;
  const yScale = (p: number) => pad.top + (1 - Math.max(0, Math.min(1, p))) * plotH;

  const maxHistFraction = useMemo(() => {
    let maxVal = 0.1;
    for (const s of seriesList) {
      for (const h of s.histogram) {
        if (h.fraction > maxVal) maxVal = h.fraction;
      }
    }
    return maxVal * 1.12;
  }, [seriesList]);

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const hoveredBin =
    hoveredBinIndex !== null
      ? focusSeries.bins.find((b) => b.index === hoveredBinIndex && b.count > 0) ?? null
      : null;

  const hoveredUncalBin =
    hoveredBinIndex !== null && uncalibratedSeries
      ? uncalibratedSeries.bins.find((b) => b.index === hoveredBinIndex && b.count > 0) ?? null
      : null;

  return (
    <div className="bg-white border border-slate-200 rounded-lg">
      {/* Header Bar */}
      <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Reliability Diagram &amp; Score Density
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {compareMode === 'calibrators'
              ? `${run.models[selectedModel].model.name} · Comparing uncalibrated vs. calibrated curves on ${run.splits.test.length} test cases`
              : `${run.models[selectedModel].variants[selectedMethod].calibrator.name} · Comparing all three classifiers on ${run.splits.test.length} test cases`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {/* Mode segmented switch */}
          <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
            <button
              type="button"
              onClick={() => setCompareMode('calibrators')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                compareMode === 'calibrators'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              By Calibrator
            </button>
            <button
              type="button"
              onClick={() => setCompareMode('models')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                compareMode === 'models'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              By Model
            </button>
          </div>

          <button
            type="button"
            onClick={() => setShowGapShading((prev) => !prev)}
            className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
              showGapShading
                ? 'border-blue-200 bg-blue-50 text-blue-800'
                : 'border-slate-200 bg-white text-slate-600 hover:text-slate-900'
            }`}
          >
            {showGapShading ? 'Gap Shading: On' : 'Gap Shading: Off'}
          </button>
        </div>
      </div>

      {/* Interactive Legend Strip */}
      <div className="px-5 py-2.5 bg-slate-50/80 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-4">
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <svg width="20" height="10" aria-hidden="true">
              <line
                x1="0"
                y1="5"
                x2="20"
                y2="5"
                stroke="#64748b"
                strokeWidth="1.5"
                strokeDasharray="4 3"
              />
            </svg>
            <span>Perfect calibration (y = x)</span>
          </div>

          {seriesList.map((s) => {
            const isSelected =
              compareMode === 'calibrators' ? s.id === selectedMethod : s.id === selectedModel;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => {
                  if (compareMode === 'calibrators') {
                    onSelectMethod(s.id as CalibrationMethodId);
                  } else {
                    onSelectModel(s.id as ModelId);
                  }
                }}
                className={`flex items-center gap-2 text-xs transition-opacity whitespace-nowrap shrink-0 ${
                  isSelected
                    ? 'font-semibold text-slate-900'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <svg width="22" height="12" aria-hidden="true">
                  <line
                    x1="1"
                    y1="6"
                    x2="21"
                    y2="6"
                    stroke={s.color}
                    strokeWidth={isSelected ? 2.2 : 1.5}
                    strokeDasharray={s.dashArray}
                  />
                  {renderMarker(s.marker, 11, 6, 3, s.color, isSelected)}
                </svg>
                <span>{s.label}</span>
                <span className="font-mono tabular-nums text-slate-500">
                  ({s.ece.toFixed(3)})
                </span>
              </button>
            );
          })}
        </div>

        <span className="text-xs text-slate-500 font-mono tabular-nums">
          Hover bins to inspect gap
        </span>
      </div>

      {/* Main Chart + Aligned Histogram */}
      <div className="p-4">
        <div className="relative">
          <svg
            viewBox={`0 0 ${width} ${mainHeight}`}
            className="w-full h-auto block select-none cursor-crosshair"
            role="img"
            aria-label="Reliability diagram comparing predicted probabilities against empirical positive frequencies"
            onMouseLeave={() => setHoveredBinIndex(null)}
          >
            {/* Background plot area */}
            <rect
              x={pad.left}
              y={pad.top}
              width={plotW}
              height={plotH}
              fill="#fcfdfe"
              stroke="#e2e8f0"
              strokeWidth={1}
            />

            {/* Gridlines & Ticks */}
            {ticks.map((t) => {
              const x = xScale(t);
              const y = yScale(t);
              return (
                <g key={t}>
                  <line
                    x1={x}
                    y1={pad.top}
                    x2={x}
                    y2={pad.top + plotH}
                    stroke="#e2e8f0"
                    strokeWidth={1}
                  />
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={pad.left + plotW}
                    y2={y}
                    stroke="#e2e8f0"
                    strokeWidth={1}
                  />
                  <text
                    x={x}
                    y={pad.top + plotH + 16}
                    textAnchor="middle"
                    className="fill-slate-500 text-[10px] font-mono tabular-nums"
                  >
                    {t.toFixed(1)}
                  </text>
                  <text
                    x={pad.left - 10}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono tabular-nums"
                  >
                    {t.toFixed(1)}
                  </text>
                </g>
              );
            })}

            {/* Axis Titles */}
            <text
              x={pad.left + plotW / 2}
              y={mainHeight - 6}
              textAnchor="middle"
              className="fill-slate-700 text-[11px] font-medium"
            >
              Mean Predicted Probability
            </text>
            <text
              x={16}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              transform={`rotate(-90 16 ${pad.top + plotH / 2})`}
              className="fill-slate-700 text-[11px] font-medium"
            >
              Empirical Positive Frequency
            </text>

            {/* Quadrant Annotations */}
            <text
              x={pad.left + 12}
              y={pad.top + 18}
              className="fill-slate-400 text-[10px] font-medium"
            >
              Underconfident (actual rate &gt; predicted)
            </text>
            <text
              x={pad.left + plotW - 12}
              y={pad.top + plotH - 10}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-medium"
            >
              Overconfident (predicted &gt; actual rate)
            </text>

            {/* Perfect Calibration Diagonal */}
            <line
              x1={xScale(0)}
              y1={yScale(0)}
              x2={xScale(1)}
              y2={yScale(1)}
              stroke="#64748b"
              strokeWidth={1.5}
              strokeDasharray="5 4"
            />

            {/* Calibration Gap Shading for Active Focus Series */}
            {showGapShading &&
              focusSeries.bins
                .filter((b) => b.count > 0)
                .map((b) => {
                  const cx = xScale(b.meanPredicted);
                  const yPred = yScale(b.meanPredicted);
                  const yEmp = yScale(b.empiricalPositiveRate);
                  const barW = Math.max(8, (b.upper - b.lower) * plotW * 0.45);
                  const isOverconfident = b.meanPredicted > b.empiricalPositiveRate;
                  return (
                    <g key={`gap-${b.index}`}>
                      <rect
                        x={cx - barW / 2}
                        y={Math.min(yPred, yEmp)}
                        width={barW}
                        height={Math.abs(yEmp - yPred)}
                        fill={isOverconfident ? 'rgba(220, 38, 38, 0.14)' : 'rgba(29, 78, 216, 0.14)'}
                        stroke={isOverconfident ? 'rgba(220, 38, 38, 0.35)' : 'rgba(29, 78, 216, 0.35)'}
                        strokeWidth={0.75}
                      />
                    </g>
                  );
                })}

            {/* Hover vertical crosshair */}
            {hoveredBin && (
              <line
                x1={xScale(hoveredBin.meanPredicted)}
                y1={pad.top}
                x2={xScale(hoveredBin.meanPredicted)}
                y2={pad.top + plotH}
                stroke="#94a3b8"
                strokeWidth={1}
                strokeDasharray="3 3"
              />
            )}

            {/* Series Lines & Markers */}
            {seriesList.map((s) => {
              const populated = s.bins.filter((b) => b.count > 0);
              if (populated.length === 0) return null;
              const isFocus = s.id === focusSeries.id;
              const opacity = isFocus ? 1 : s.isHighlighted ? 0.85 : 0.4;
              const pathData = populated
                .map(
                  (b, idx) =>
                    `${idx === 0 ? 'M' : 'L'} ${xScale(b.meanPredicted).toFixed(1)} ${yScale(
                      b.empiricalPositiveRate
                    ).toFixed(1)}`
                )
                .join(' ');

              return (
                <g key={s.id} opacity={opacity}>
                  <path
                    d={pathData}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={isFocus ? 2.5 : 1.75}
                    strokeDasharray={s.dashArray}
                    strokeLinejoin="round"
                  />
                  {populated.map((b) => {
                    const cx = xScale(b.meanPredicted);
                    const cy = yScale(b.empiricalPositiveRate);
                    const isHovered = hoveredBinIndex === b.index && isFocus;
                    return (
                      <g key={`${s.id}-${b.index}`}>
                        {renderMarker(
                          s.marker,
                          cx,
                          cy,
                          isHovered ? 5.2 : isFocus ? 3.8 : 3.0,
                          s.color,
                          isFocus
                        )}
                      </g>
                    );
                  })}
                </g>
              );
            })}

            {/* Invisible interactive hover bands over focus bins */}
            {focusSeries.bins
              .filter((b) => b.count > 0)
              .map((b) => {
                const x1 = xScale(b.lower);
                const x2 = xScale(b.upper);
                return (
                  <rect
                    key={`hit-${b.index}`}
                    x={x1}
                    y={pad.top}
                    width={Math.max(12, x2 - x1)}
                    height={plotH}
                    fill="transparent"
                    onMouseEnter={() => setHoveredBinIndex(b.index)}
                  />
                );
              })}
          </svg>

          {/* Precision Hover HUD */}
          {hoveredBin && (
            <div className="mt-2 px-3.5 py-2.5 bg-slate-900 text-slate-100 rounded-md text-xs font-mono tabular-nums flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-4">
                <span className="text-slate-400">
                  Bin [{hoveredBin.lower.toFixed(2)}, {hoveredBin.upper.toFixed(2)}] · n ={' '}
                  {hoveredBin.count}
                </span>
                <span>
                  {focusSeries.label}: pred {(hoveredBin.meanPredicted * 100).toFixed(1)}% vs.
                  actual {(hoveredBin.empiricalPositiveRate * 100).toFixed(1)}%
                </span>
                <span
                  className={
                    hoveredBin.absGap < 0.04
                      ? 'text-emerald-400'
                      : hoveredBin.absGap < 0.09
                        ? 'text-amber-300'
                        : 'text-rose-400'
                  }
                >
                  |Gap| = {(hoveredBin.absGap * 100).toFixed(2)}% (
                  {hoveredBin.calibrationGap >= 0 ? 'overconfident' : 'underconfident'})
                </span>
              </div>
              {hoveredUncalBin && focusSeries.id !== 'uncalibrated' && (
                <span className="text-slate-400">
                  Uncalibrated |Gap|: {(hoveredUncalBin.absGap * 100).toFixed(2)}%
                </span>
              )}
            </div>
          )}
        </div>

        {/* Aligned Predicted Probability Distribution Histogram */}
        <div className="mt-2 pt-2 border-t border-slate-100">
          <div className="flex items-center justify-between px-1 mb-1">
            <span className="text-[11px] font-medium text-slate-600">
              Test Probability Density — {focusSeries.label}
              {compareMode === 'calibrators' && focusSeries.id !== 'uncalibrated'
                ? ' (filled) vs. Uncalibrated (outline)'
                : ''}
            </span>
            <span className="text-[11px] font-mono tabular-nums text-slate-500">
              Mean pred:{' '}
              {(
                run.models[selectedModel].variants[selectedMethod].metrics.meanPredictedProb * 100
              ).toFixed(1)}
              % · Base rate: {(run.splits.baseRate * 100).toFixed(1)}%
            </span>
          </div>

          <svg
            viewBox={`0 0 ${width} ${histHeight}`}
            className="w-full h-auto block select-none"
            role="img"
            aria-label="Predicted probability histogram aligned with the reliability diagram"
          >
            <rect
              x={histPad.left}
              y={histPad.top}
              width={plotW}
              height={histPlotH}
              fill="#f8fafc"
              stroke="#e2e8f0"
              strokeWidth={1}
            />

            {/* Uncalibrated outline bars when inspecting a calibrated method */}
            {compareMode === 'calibrators' &&
              uncalibratedSeries &&
              focusSeries.id !== 'uncalibrated' &&
              uncalibratedSeries.histogram.map((h, i) => {
                const bx = xScale(h.lower);
                const bw = Math.max(2, xScale(h.upper) - bx - 2);
                const bh = (h.fraction / maxHistFraction) * histPlotH;
                return (
                  <rect
                    key={`uncal-h-${i}`}
                    x={bx + 1}
                    y={histPad.top + histPlotH - bh}
                    width={bw}
                    height={bh}
                    fill="none"
                    stroke="#dc2626"
                    strokeWidth={1.1}
                    strokeDasharray="2 2"
                    opacity={0.75}
                  />
                );
              })}

            {/* Active focus series filled histogram bars */}
            {focusSeries.histogram.map((h, i) => {
              const bx = xScale(h.lower);
              const bw = Math.max(2, xScale(h.upper) - bx - 2);
              const bh = (h.fraction / maxHistFraction) * histPlotH;
              return (
                <rect
                  key={`focus-h-${i}`}
                  x={bx + 1}
                  y={histPad.top + histPlotH - bh}
                  width={bw}
                  height={bh}
                  fill={focusSeries.color}
                  opacity={0.28}
                  stroke={focusSeries.color}
                  strokeWidth={1}
                />
              );
            })}

            {/* Base rate marker */}
            <line
              x1={xScale(run.splits.baseRate)}
              y1={histPad.top}
              x2={xScale(run.splits.baseRate)}
              y2={histPad.top + histPlotH}
              stroke="#0f172a"
              strokeWidth={1}
              strokeDasharray="3 2"
            />

            {/* X-axis ticks */}
            {ticks.map((t) => (
              <text
                key={`ht-${t}`}
                x={xScale(t)}
                y={histPad.top + histPlotH + 16}
                textAnchor="middle"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                {t.toFixed(1)}
              </text>
            ))}

            <text
              x={histPad.left - 8}
              y={histPad.top + 10}
              textAnchor="end"
              className="fill-slate-500 text-[9px] font-mono tabular-nums"
            >
              {(maxHistFraction * 100).toFixed(0)}%
            </text>
            <text
              x={histPad.left - 8}
              y={histPad.top + histPlotH}
              textAnchor="end"
              className="fill-slate-500 text-[9px] font-mono tabular-nums"
            >
              0%
            </text>
          </svg>
        </div>
      </div>
    </div>
  );
};
