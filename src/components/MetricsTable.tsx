import React, { useState } from 'react';
import { CALIBRATION_ORDER, MODEL_ORDER } from '../ml/pipeline';
import { CalibrationMethodId, ExperimentRunResult, ModelId } from '../ml/types';

interface MetricsTableProps {
  run: ExperimentRunResult;
  selectedModel: ModelId;
  selectedMethod: CalibrationMethodId;
  onSelectPair: (modelId: ModelId, methodId: CalibrationMethodId) => void;
  onExportCsv: (modelId: ModelId) => void;
}

export const MetricsTable: React.FC<MetricsTableProps> = ({
  run,
  selectedModel,
  selectedMethod,
  onSelectPair,
  onExportCsv,
}) => {
  const [modelFilter, setModelFilter] = useState<ModelId | 'all'>('all');

  const visibleModels = modelFilter === 'all' ? MODEL_ORDER : [modelFilter];

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Held-Out Test Calibration &amp; Ranking Metrics
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Click any row to inspect its reliability diagram · Monotonic calibration improves ECE &amp; Log Loss while preserving ROC-AUC
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center p-0.5 bg-slate-100 rounded-md border border-slate-200">
            <button
              type="button"
              onClick={() => setModelFilter('all')}
              className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                modelFilter === 'all'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              All Models
            </button>
            {MODEL_ORDER.map((mId) => (
              <button
                key={mId}
                type="button"
                onClick={() => setModelFilter(mId)}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  modelFilter === mId
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {run.models[mId].model.shortName}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => onExportCsv(selectedModel)}
            className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
          >
            Download CSV ({run.models[selectedModel].model.shortName})
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left border-collapse">
          <thead>
            <tr className="border-b border-slate-200 bg-slate-50 text-[11px] font-medium text-slate-500">
              <th className="py-2.5 px-4">Classifier</th>
              <th className="py-2.5 px-4">Calibration</th>
              <th className="py-2.5 px-4 text-right">ECE (↓)</th>
              <th className="py-2.5 px-4 text-right">MCE (↓)</th>
              <th className="py-2.5 px-4 text-right">Brier (↓)</th>
              <th className="py-2.5 px-4 text-right">Log Loss (↓)</th>
              <th className="py-2.5 px-4 text-right">ROC-AUC (↑)</th>
              <th className="py-2.5 px-4 text-right">ECE Change</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 text-xs">
            {visibleModels.map((modelId) => {
              const modelRes = run.models[modelId];
              return CALIBRATION_ORDER.map((methodId, idx) => {
                const v = modelRes.variants[methodId];
                const m = v.metrics;
                const isSelected = modelId === selectedModel && methodId === selectedMethod;
                const isBestEce = methodId === modelRes.bestMethodByEce;
                const isBaseline = methodId === 'uncalibrated';

                return (
                  <tr
                    key={`${modelId}-${methodId}`}
                    onClick={() => onSelectPair(modelId, methodId)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-blue-50/75 text-slate-950'
                        : 'hover:bg-slate-50 text-slate-700'
                    } ${idx === 0 && modelFilter === 'all' ? 'border-t border-slate-200' : ''}`}
                  >
                    <td className="py-2.5 px-4 font-medium text-slate-900 whitespace-nowrap">
                      {idx === 0 ? modelRes.model.name : <span className="text-slate-400">↳</span>}
                    </td>
                    <td className="py-2.5 px-4 whitespace-nowrap">
                      <span className={isSelected ? 'font-semibold text-blue-800' : ''}>
                        {v.calibrator.shortName}
                      </span>
                      {isBestEce && (
                        <span className="ml-2 text-[11px] font-medium text-emerald-700">
                          · Best ECE
                        </span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums font-medium text-slate-900">
                      {m.ece.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-600">
                      {m.mce.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {m.brierScore.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-700">
                      {m.logLoss.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      {m.rocAuc.toFixed(4)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums whitespace-nowrap">
                      {isBaseline ? (
                        <span className="text-slate-400">Baseline</span>
                      ) : v.eceReductionPct >= 0 ? (
                        <span className="text-emerald-700 font-medium">
                          ↓ {v.eceReductionPct.toFixed(1)}%
                        </span>
                      ) : (
                        <span className="text-rose-700 font-medium">
                          ↑ {Math.abs(v.eceReductionPct).toFixed(1)}%
                        </span>
                      )}
                    </td>
                  </tr>
                );
              });
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
