import React from 'react';
import { MODEL_ORDER } from '../ml/pipeline';
import { ExperimentRunResult } from '../ml/types';

interface TechnicalReportProps {
  run: ExperimentRunResult;
  onExportMarkdown: () => void;
}

export const TechnicalReport: React.FC<TechnicalReportProps> = ({ run, onExportMarkdown }) => {
  const { splits, config, models } = run;

  const lrRaw = models.logistic.variants.uncalibrated.metrics;
  const lrBest = models.logistic.variants[models.logistic.bestMethodByEce];
  const rfRaw = models.random_forest.variants.uncalibrated.metrics;
  const rfBest = models.random_forest.variants[models.random_forest.bestMethodByEce];
  const gbdtRaw = models.gbdt.variants.uncalibrated.metrics;
  const gbdtBest = models.gbdt.variants[models.gbdt.bestMethodByEce];

  // Determine overall best calibrated model by lowest Brier score
  const overallWinner = MODEL_ORDER.map((id) => ({
    model: models[id].model,
    variant: models[id].variants[models[id].bestMethodByBrier],
  })).sort((a, b) => a.variant.metrics.brierScore - b.variant.metrics.brierScore)[0];

  return (
    <article className="bg-white border border-slate-200 rounded-lg divide-y divide-slate-200">
      {/* Report Header */}
      <div className="p-6 flex flex-wrap items-start justify-between gap-4">
        <div className="max-w-3xl">
          <div className="text-xs text-slate-500">
            Empirical Findings · {splits.metadata.name} · {config.sampleSize.toLocaleString()} samples · Seed {config.seed}
          </div>
          <h2 className="text-xl font-semibold text-slate-900 mt-1.5">
            Calibration Evaluation Report: From Ranking Accuracy to Trustworthy Risk Scores
          </h2>
          <p className="text-sm text-slate-600 mt-2 leading-relaxed">
            A quantitative comparison of Logistic Regression, Random Forest, and Gradient Boosted
            Decision Trees before and after Platt Scaling, Isotonic Regression (PAVA), and
            Temperature Scaling on a leak-free held-out test set.
          </p>
        </div>

        <button
          type="button"
          onClick={onExportMarkdown}
          className="px-4 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
        >
          Export Markdown Report
        </button>
      </div>

      {/* Executive Summary Metrics Strip */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-slate-200 bg-slate-50/60">
        <div className="p-5">
          <div className="text-xs text-slate-500">Top Overall Calibrated Model</div>
          <div className="text-sm font-semibold text-slate-900 mt-1">
            {overallWinner.model.shortName} + {overallWinner.variant.calibrator.shortName}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600 mt-1">
            Brier {overallWinner.variant.metrics.brierScore.toFixed(4)} · AUC{' '}
            {overallWinner.variant.metrics.rocAuc.toFixed(4)}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-500">GBDT ECE Improvement</div>
          <div className="text-sm font-mono tabular-nums font-semibold text-emerald-700 mt-1">
            {gbdtRaw.ece.toFixed(4)} → {gbdtBest.metrics.ece.toFixed(4)}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600 mt-1">
            {gbdtBest.eceReductionPct >= 0 ? '↓' : '↑'}{' '}
            {Math.abs(gbdtBest.eceReductionPct).toFixed(1)}% via {gbdtBest.calibrator.shortName}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-500">Random Forest ECE Improvement</div>
          <div className="text-sm font-mono tabular-nums font-semibold text-emerald-700 mt-1">
            {rfRaw.ece.toFixed(4)} → {rfBest.metrics.ece.toFixed(4)}
          </div>
          <div className="text-xs font-mono tabular-nums text-slate-600 mt-1">
            {rfBest.eceReductionPct >= 0 ? '↓' : '↑'}{' '}
            {Math.abs(rfBest.eceReductionPct).toFixed(1)}% via {rfBest.calibrator.shortName}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-slate-500">Strict Evaluation Split</div>
          <div className="text-sm font-mono tabular-nums font-semibold text-slate-900 mt-1">
            {splits.train.length} / {splits.calibration.length} / {splits.test.length}
          </div>
          <div className="text-xs text-slate-600 mt-1">
            Train / Calibration / Test (Base rate {(splits.baseRate * 100).toFixed(1)}%)
          </div>
        </div>
      </div>

      {/* Report Body Sections */}
      <div className="p-6 grid grid-cols-1 lg:grid-cols-2 gap-8 text-sm text-slate-700 leading-relaxed">
        <section className="space-y-3">
          <h3 className="text-base font-semibold text-slate-900">
            01. Experimental Design &amp; Leakage Prevention
          </h3>
          <p>
            Evaluating probability calibration requires strict separation between model fitting,
            calibrator fitting, and performance measurement. Each dataset is generated with
            realistic nonlinear feature interactions and split via stratified sampling into{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {splits.train.length} training
            </span>{' '}
            (60%),{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {splits.calibration.length} calibration
            </span>{' '}
            (20%), and{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {splits.test.length} test
            </span>{' '}
            (20%) instances.
          </p>
          <p>
            Fitting Platt scaling or isotonic regression on the training set would mask overfitting
            and produce deceptively optimistic reliability diagrams. By fitting every calibrator
            exclusively on the held-out calibration fold and scoring on the unseen test fold, all
            reported ECE, MCE, Brier, and Log Loss metrics reflect genuine out-of-sample
            generalization.
          </p>
        </section>

        <section className="space-y-3">
          <h3 className="text-base font-semibold text-slate-900">
            02. Classifier Calibration Signatures
          </h3>
          <p>
            <strong>Logistic Regression</strong> directly optimizes binary cross-entropy (a strictly
            proper scoring rule), producing a baseline ECE of{' '}
            <span className="font-mono tabular-nums text-slate-900">{lrRaw.ece.toFixed(4)}</span>{' '}
            and ROC-AUC of{' '}
            <span className="font-mono tabular-nums text-slate-900">{lrRaw.rocAuc.toFixed(4)}</span>
            . Because it assumes additive linear log-odds, it cannot capture sharp multi-feature
            risk thresholds as effectively as tree ensembles.
          </p>
          <p>
            <strong>Random Forest</strong> achieves{' '}
            <span className="font-mono tabular-nums text-slate-900">{rfRaw.rocAuc.toFixed(4)}</span>{' '}
            ROC-AUC with raw ECE{' '}
            <span className="font-mono tabular-nums text-slate-900">{rfRaw.ece.toFixed(4)}</span>.
            Averaging randomized trees introduces variance that pushes predicted probabilities away
            from 0 and 1, often underestimating risk on extreme high-probability cases.
          </p>
          <p>
            <strong>Gradient Boosted Trees</strong> delivers{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {gbdtRaw.rocAuc.toFixed(4)}
            </span>{' '}
            ROC-AUC, yet exhibits a raw ECE of{' '}
            <span className="font-mono tabular-nums text-slate-900">{gbdtRaw.ece.toFixed(4)}</span>{' '}
            and Log Loss of{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {gbdtRaw.logLoss.toFixed(4)}
            </span>
            . Stagewise additive updates aggressively separate training margins, pushing unseen test
            predictions toward overconfident extremes.
          </p>
        </section>

        <section className="space-y-3">
          <h3 className="text-base font-semibold text-slate-900">
            03. Parametric vs. Non-Parametric Calibration Trade-Offs
          </h3>
          <p>
            <strong>Platt Scaling</strong> fits a two-parameter logistic map{' '}
            <span className="font-mono text-xs text-slate-900">
              σ(a · logit(p) + b)
            </span>{' '}
            with Laplace target smoothing. On Gradient Boosted Trees, it adjusts raw ECE from{' '}
            <span className="font-mono tabular-nums text-slate-900">{gbdtRaw.ece.toFixed(4)}</span>{' '}
            to{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {models.gbdt.variants.platt.metrics.ece.toFixed(4)}
            </span>{' '}
            and performs reliably even when calibration samples are limited.
          </p>
          <p>
            <strong>Isotonic Regression (PAVA)</strong> learns an unconstrained monotonic
            step-function directly from empirical frequencies (yielding{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {models.gbdt.variants.isotonic.metrics.ece.toFixed(4)}
            </span>{' '}
            ECE on GBDT and{' '}
            <span className="font-mono tabular-nums text-slate-900">
              {models.random_forest.variants.isotonic.metrics.ece.toFixed(4)}
            </span>{' '}
            on Random Forest). It corrects asymmetric or non-sigmoidal distortions that Platt cannot
            represent, though it requires larger calibration splits (typically &gt;400 samples) to
            avoid step-function variance.
          </p>
          <p>
            <strong>Temperature Scaling</strong> tunes a single scalar{' '}
            <span className="font-mono text-xs text-slate-900">T</span> over raw logits (fitted{' '}
            <span className="font-mono text-xs text-slate-900">
              {models.gbdt.variants.temperature.calibrator.paramsDescription}
            </span>{' '}
            on GBDT). Because it is strictly monotonic, it preserves exact ROC-AUC while correcting
            global overconfidence or compression with minimal risk of overfitting.
          </p>
        </section>

        <section className="space-y-3">
          <h3 className="text-base font-semibold text-slate-900">
            04. Why Calibrated Probabilities Matter in Decision-Making
          </h3>
          <p>
            Hard class labels discard uncertainty, and high ROC-AUC only guarantees correct
            pairwise ordering—not accurate probability magnitudes. In production risk systems,
            decisions depend directly on expected value:
          </p>
          <ul className="space-y-2 text-slate-700 list-disc pl-5">
            <li>
              <strong>Healthcare Diagnostics:</strong> Ordering an invasive biopsy or high-cost
              preventive therapy depends on whether a patient&apos;s true risk exceeds the clinical
              harm-benefit threshold (e.g., 5%–15%). An overconfident 40% score that actually
              corresponds to 12% prevalence leads to unnecessary procedures.
            </li>
            <li>
              <strong>Financial Fraud &amp; Credit Risk:</strong> Expected loss equals{' '}
              <span className="font-mono text-xs text-slate-900">P(default) × Exposure</span>.
              Uncalibrated probabilities systematically misprice reserves, distort interest rates,
              and misallocate manual review teams.
            </li>
            <li>
              <strong>Customer Churn &amp; Retention Marketing:</strong> Retention discounts are
              profitable only when{' '}
              <span className="font-mono text-xs text-slate-900">
                P(churn) × LTV &gt; Offer Cost
              </span>
              . Calibrated scores turn a classifier directly into an automated ROI optimizer via the
              Bayes threshold{' '}
              <span className="font-mono text-xs text-slate-900">t* = C_FP / (C_FP + C_FN)</span>.
            </li>
          </ul>
          <p className="pt-1 text-xs text-slate-500">
            Summary takeaway: Ranking tells you <em>who</em> is riskier; calibration tells you{' '}
            <em>how much risk you actually hold</em>. Even for Logistic Regression, post-hoc
            verification ({lrRaw.ece.toFixed(4)} → {lrBest.metrics.ece.toFixed(4)} ECE) confirms
            trustworthiness before deploying probability thresholds.
          </p>
        </section>
      </div>
    </article>
  );
};
