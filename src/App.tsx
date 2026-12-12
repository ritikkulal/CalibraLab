import React, { useCallback, useMemo, useState } from 'react';
import { Download, RefreshCw } from 'lucide-react';
import { CalibrationComparisonCharts } from './components/CalibrationComparisonCharts';
import { MetricsTable } from './components/MetricsTable';
import { ReliabilityDiagram } from './components/ReliabilityDiagram';
import { RiskDecisionSimulator } from './components/RiskDecisionSimulator';
import { TechnicalReport } from './components/TechnicalReport';
import { DATASET_CATALOG } from './ml/datasets';
import {
  buildMarkdownReport,
  buildPredictionsCsv,
  CALIBRATION_ORDER,
  MODEL_ORDER,
  runCalibrationExperiment,
} from './ml/pipeline';
import {
  BinningStrategy,
  CalibrationMethodId,
  DatasetId,
  ExperimentConfig,
  ModelId,
} from './ml/types';

type WorkspaceTab = 'overview' | 'diagnostics' | 'simulator' | 'report';

const DEFAULT_CONFIG: ExperimentConfig = {
  datasetId: 'churn',
  sampleSize: 2400,
  seed: 42,
  numBins: 10,
  binningStrategy: 'uniform',
};

const DATASET_IDS: DatasetId[] = ['churn', 'fraud', 'disease'];

function triggerFileDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}

export default function App() {
  const [config, setConfig] = useState<ExperimentConfig>(DEFAULT_CONFIG);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('overview');
  const [selectedModel, setSelectedModel] = useState<ModelId>('random_forest');
  const [selectedMethod, setSelectedMethod] = useState<CalibrationMethodId>('platt');
  const [exportNotice, setExportNotice] = useState<string | null>(null);

  const run = useMemo(() => runCalibrationExperiment(config), [config]);

  const activeModelResult = run.models[selectedModel];
  const rawVariant = activeModelResult.variants.uncalibrated;
  const activeVariant = activeModelResult.variants[selectedMethod];

  const showExportFeedback = useCallback((message: string) => {
    setExportNotice(message);
    window.setTimeout(() => {
      setExportNotice((curr) => (curr === message ? null : curr));
    }, 2800);
  }, []);

  const handleExportReport = useCallback(() => {
    const markdown = buildMarkdownReport(run);
    triggerFileDownload(
      `calibration-report-${run.config.datasetId}-seed${run.config.seed}.md`,
      markdown,
      'text/markdown;charset=utf-8'
    );
    showExportFeedback('Exported Markdown report');
  }, [run, showExportFeedback]);

  const handleExportCsv = useCallback(
    (modelId: ModelId) => {
      const csv = buildPredictionsCsv(run, modelId);
      triggerFileDownload(
        `calibrated-scores-${run.config.datasetId}-${modelId}.csv`,
        csv,
        'text/csv;charset=utf-8'
      );
      showExportFeedback(`Exported ${run.models[modelId].model.shortName} test scores CSV`);
    },
    [run, showExportFeedback]
  );

  const handleDatasetChange = (datasetId: DatasetId) => {
    setConfig((prev) => ({ ...prev, datasetId }));
  };

  const handleNewSeedRetrain = () => {
    setConfig((prev) => ({ ...prev, seed: prev.seed + 7 }));
  };

  const navItems: Array<{ id: WorkspaceTab; label: string }> = [
    { id: 'overview', label: 'Overview' },
    { id: 'diagnostics', label: 'Diagnostics' },
    { id: 'simulator', label: 'Risk Simulator' },
    { id: 'report', label: 'Report' },
  ];

  const isComparingCalibrated = selectedMethod !== 'uncalibrated';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-20 bg-white border-b border-slate-200">
        <div className="max-w-[1440px] mx-auto px-6 h-14 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line brand title */}
          <button
            type="button"
            onClick={() => setActiveTab('overview')}
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-blue-600 rounded"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            CalibraLab
          </button>

          {/* Zone 2: 4 concise single-line text navigation links */}
          <nav
            aria-label="Primary sections"
            className="flex items-center gap-6 overflow-x-auto no-scrollbar"
          >
            {navItems.map((item) => {
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`py-4 text-sm font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 ${
                    isActive
                      ? 'border-blue-700 text-slate-950'
                      : 'border-transparent text-slate-600 hover:text-slate-900 hover:border-slate-300'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={handleExportReport}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Export Report</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main Asymmetric Scientific Workbench */}
      <div className="max-w-[1440px] w-full mx-auto px-6 py-6 flex-1 grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Experiment Parameter & Model Control Column */}
        <aside className="lg:col-span-3 space-y-5 lg:sticky lg:top-20">
          {/* Dataset Selection Panel */}
          <section className="bg-white border border-slate-200 rounded-lg p-4">
            <h2 className="text-xs font-semibold text-slate-900 mb-3">Decision Domain Dataset</h2>
            <div className="space-y-1.5">
              {DATASET_IDS.map((id) => {
                const ds = DATASET_CATALOG[id];
                const active = config.datasetId === id;
                return (
                  <button
                    key={id}
                    type="button"
                    onClick={() => handleDatasetChange(id)}
                    className={`w-full text-left px-3 py-2.5 rounded-md border transition-colors ${
                      active
                        ? 'bg-blue-50/70 border-blue-300 text-slate-950'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    <div className="text-xs font-semibold">{ds.name}</div>
                    <div className="text-[11px] text-slate-500 mt-0.5">{ds.domain}</div>
                  </button>
                );
              })}
            </div>
            <p className="text-xs text-slate-500 mt-3 leading-relaxed">
              {run.splits.metadata.summary}
            </p>
          </section>

          {/* Classifier & Calibrator Focus Panel */}
          <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-4">
            <div>
              <h2 className="text-xs font-semibold text-slate-900 mb-2.5">Active Classifier</h2>
              <div className="space-y-1.5">
                {MODEL_ORDER.map((mId) => {
                  const res = run.models[mId];
                  const active = selectedModel === mId;
                  return (
                    <button
                      key={mId}
                      type="button"
                      onClick={() => setSelectedModel(mId)}
                      className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-md border text-xs transition-colors ${
                        active
                          ? 'bg-slate-900 border-slate-900 text-white'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <span className="font-medium truncate">{res.model.shortName}</span>
                      <span
                        className={`font-mono tabular-nums text-[11px] shrink-0 ${
                          active ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        AUC {res.variants.uncalibrated.metrics.rocAuc.toFixed(3)}
                      </span>
                    </button>
                  );
                })}
              </div>
              <p className="text-[11px] text-slate-500 mt-2 leading-relaxed">
                {activeModelResult.model.description}
              </p>
            </div>

            <div className="pt-3 border-t border-slate-100">
              <h2 className="text-xs font-semibold text-slate-900 mb-2.5">Calibration Technique</h2>
              <div className="space-y-1.5">
                {CALIBRATION_ORDER.map((cId) => {
                  const v = activeModelResult.variants[cId];
                  const active = selectedMethod === cId;
                  const isBest = cId === activeModelResult.bestMethodByEce;
                  return (
                    <button
                      key={cId}
                      type="button"
                      onClick={() => setSelectedMethod(cId)}
                      className={`w-full flex items-center justify-between gap-2 px-3 py-2 rounded-md border text-xs transition-colors ${
                        active
                          ? 'bg-blue-700 border-blue-700 text-white'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <span className="font-medium truncate">
                        {v.calibrator.shortName}
                        {isBest && !active ? ' *' : ''}
                      </span>
                      <span
                        className={`font-mono tabular-nums text-[11px] shrink-0 ${
                          active ? 'text-blue-100' : 'text-slate-500'
                        }`}
                      >
                        ECE {v.metrics.ece.toFixed(4)}
                      </span>
                    </button>
                  );
                })}
              </div>
              <p className="text-[11px] text-slate-500 mt-2 font-mono tabular-nums">
                {activeVariant.calibrator.paramsDescription}
              </p>
            </div>
          </section>

          {/* Experiment Settings */}
          <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-4">
            <h2 className="text-xs font-semibold text-slate-900">Experiment Parameters</h2>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Dataset Size</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {config.sampleSize.toLocaleString()} rows
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {[1200, 2400, 3600].map((sz) => (
                  <button
                    key={sz}
                    type="button"
                    onClick={() => setConfig((prev) => ({ ...prev, sampleSize: sz }))}
                    className={`py-1.5 text-xs font-mono tabular-nums rounded border transition-colors ${
                      config.sampleSize === sz
                        ? 'bg-slate-900 border-slate-900 text-white'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {sz.toLocaleString()}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Reliability Bins</span>
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {config.numBins} bins
                </span>
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                {[5, 10, 15].map((bins) => (
                  <button
                    key={bins}
                    type="button"
                    onClick={() => setConfig((prev) => ({ ...prev, numBins: bins }))}
                    className={`py-1.5 text-xs font-mono tabular-nums rounded border transition-colors ${
                      config.numBins === bins
                        ? 'bg-slate-900 border-slate-900 text-white'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {bins}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-600">Binning Method</span>
                <span className="text-slate-500 text-[11px]">
                  {config.binningStrategy === 'uniform' ? 'Fixed width' : 'Equal count'}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5">
                {(['uniform', 'quantile'] as BinningStrategy[]).map((strat) => (
                  <button
                    key={strat}
                    type="button"
                    onClick={() => setConfig((prev) => ({ ...prev, binningStrategy: strat }))}
                    className={`py-1.5 text-xs font-medium rounded border transition-colors capitalize ${
                      config.binningStrategy === strat
                        ? 'bg-slate-900 border-slate-900 text-white'
                        : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                    }`}
                  >
                    {strat}
                  </button>
                ))}
              </div>
            </div>

            <div className="pt-2 border-t border-slate-100">
              <button
                type="button"
                onClick={handleNewSeedRetrain}
                className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-md transition-colors"
              >
                <RefreshCw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Resample &amp; Retrain (Seed {config.seed})</span>
              </button>
            </div>
          </section>
        </aside>

        {/* Main Analytical Workspace */}
        <main className="lg:col-span-9 space-y-6 min-w-0">
          {/* Context Header (Zero-Pill Clean Typography) */}
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-slate-950">
                {run.splits.metadata.name}
              </h1>
              <div className="mt-1 flex flex-wrap items-center gap-2 text-xs text-slate-500">
                <span className="font-medium text-slate-700">{activeModelResult.model.name}</span>
                <span aria-hidden="true">·</span>
                <span>{activeVariant.calibrator.name}</span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  {run.splits.train.length} train / {run.splits.calibration.length} cal /{' '}
                  {run.splits.test.length} test
                </span>
                <span aria-hidden="true">·</span>
                <span className="font-mono tabular-nums">
                  Base rate {(run.splits.baseRate * 100).toFixed(1)}%
                </span>
              </div>
            </div>

            {exportNotice && (
              <div
                role="status"
                className="text-xs font-medium text-emerald-800 bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded-md"
              >
                {exportNotice}
              </div>
            )}
          </div>

          {/* 4-Column Precision KPI Strip */}
          <section
            aria-label="Key calibration metrics"
            className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4"
          >
            {/* KPI 1: ECE */}
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Expected Calibration Error (ECE)</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-mono tabular-nums font-semibold text-slate-950">
                  {activeVariant.metrics.ece.toFixed(4)}
                </span>
                {isComparingCalibrated ? (
                  <span
                    className={`text-xs font-mono tabular-nums font-medium ${
                      activeVariant.eceReductionPct >= 0 ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {activeVariant.eceReductionPct >= 0 ? '↓' : '↑'}{' '}
                    {Math.abs(activeVariant.eceReductionPct).toFixed(1)}%
                  </span>
                ) : (
                  <span className="text-xs text-slate-400">Baseline</span>
                )}
              </div>
              <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
                Raw: {rawVariant.metrics.ece.toFixed(4)} · MCE:{' '}
                {activeVariant.metrics.mce.toFixed(3)}
              </div>
            </div>

            {/* KPI 2: Brier Score */}
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Brier Score (MSE)</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-mono tabular-nums font-semibold text-slate-950">
                  {activeVariant.metrics.brierScore.toFixed(4)}
                </span>
                {isComparingCalibrated ? (
                  <span
                    className={`text-xs font-mono tabular-nums font-medium ${
                      activeVariant.brierReductionPct >= 0 ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {activeVariant.brierReductionPct >= 0 ? '↓' : '↑'}{' '}
                    {Math.abs(activeVariant.brierReductionPct).toFixed(1)}%
                  </span>
                ) : (
                  <span className="text-xs text-slate-400">Baseline</span>
                )}
              </div>
              <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
                Reliability: {activeVariant.metrics.brierDecomposition.reliability.toFixed(4)}
              </div>
            </div>

            {/* KPI 3: Log Loss */}
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">Log Loss (Cross-Entropy)</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-mono tabular-nums font-semibold text-slate-950">
                  {activeVariant.metrics.logLoss.toFixed(4)}
                </span>
                {isComparingCalibrated ? (
                  <span
                    className={`text-xs font-mono tabular-nums font-medium ${
                      activeVariant.logLossReductionPct >= 0 ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {activeVariant.logLossReductionPct >= 0 ? '↓' : '↑'}{' '}
                    {Math.abs(activeVariant.logLossReductionPct).toFixed(1)}%
                  </span>
                ) : (
                  <span className="text-xs text-slate-400">Baseline</span>
                )}
              </div>
              <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
                Raw Log Loss: {rawVariant.metrics.logLoss.toFixed(4)}
              </div>
            </div>

            {/* KPI 4: ROC-AUC */}
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <div className="text-xs text-slate-500">ROC-AUC (Ranking Quality)</div>
              <div className="mt-1.5 flex items-baseline gap-2">
                <span className="text-2xl font-mono tabular-nums font-semibold text-slate-950">
                  {activeVariant.metrics.rocAuc.toFixed(4)}
                </span>
                <span className="text-xs text-blue-700 font-medium">Preserved</span>
              </div>
              <div className="mt-1 text-[11px] font-mono tabular-nums text-slate-500">
                Mean bias:{' '}
                {activeVariant.metrics.biasError >= 0 ? '+' : ''}
                {(activeVariant.metrics.biasError * 100).toFixed(2)}%
              </div>
            </div>
          </section>

          {/* Active Workspace Tab Views */}
          {activeTab === 'overview' && (
            <div className="space-y-6">
              <ReliabilityDiagram
                run={run}
                selectedModel={selectedModel}
                selectedMethod={selectedMethod}
                onSelectModel={setSelectedModel}
                onSelectMethod={setSelectedMethod}
              />

              <MetricsTable
                run={run}
                selectedModel={selectedModel}
                selectedMethod={selectedMethod}
                onSelectPair={(mId, cId) => {
                  setSelectedModel(mId);
                  setSelectedMethod(cId);
                }}
                onExportCsv={handleExportCsv}
              />
            </div>
          )}

          {activeTab === 'diagnostics' && (
            <div className="space-y-6">
              <CalibrationComparisonCharts
                run={run}
                selectedModel={selectedModel}
                selectedMethod={selectedMethod}
              />
              <MetricsTable
                run={run}
                selectedModel={selectedModel}
                selectedMethod={selectedMethod}
                onSelectPair={(mId, cId) => {
                  setSelectedModel(mId);
                  setSelectedMethod(cId);
                }}
                onExportCsv={handleExportCsv}
              />
            </div>
          )}

          {activeTab === 'simulator' && (
            <RiskDecisionSimulator
              run={run}
              selectedModel={selectedModel}
              selectedMethod={selectedMethod}
            />
          )}

          {activeTab === 'report' && (
            <TechnicalReport run={run} onExportMarkdown={handleExportReport} />
          )}
        </main>
      </div>

      {/* Quiet Editorial Footer */}
      <footer className="border-t border-slate-200 bg-white mt-8">
        <div className="max-w-[1440px] mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>
            CalibraLab · Strict 60/20/20 Train / Calibration / Test Evaluation Pipeline
          </span>
          <span className="font-mono tabular-nums">
            Models trained in {run.totalRuntimeMs.toFixed(0)} ms · {run.config.numBins}{' '}
            {run.config.binningStrategy} bins
          </span>
        </div>
      </footer>
    </div>
  );
}
