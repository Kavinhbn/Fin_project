import type { ColumnDef } from '@tanstack/react-table'
import { api } from '../../api/client'
import { useResource } from '../../api/cache'
import type { BaselineRow, ModelCard, SubgroupRow } from '../../api/types'
import { PageHeader } from '../../app/PageHeader'
import { useApp } from '../../app/context'
import { CalibrationChart } from '../../charts/CalibrationChart'
import { KpiCard } from '../../ui/KpiCard'
import { ErrorState, SkeletonRows } from '../../ui/States'
import { DataTable } from '../../ui/Table'

// ─── Model & evidence ───
const f2 = (v: number): string => v.toFixed(2)

const SUBGROUP_COLS: ColumnDef<SubgroupRow, unknown>[] = [
  { id: 'group', header: 'Subgroup', size: 140, accessorFn: (r) => r.group },
  { id: 'n', header: 'Cohort N', size: 90, accessorFn: (r) => r.n, cell: (c) => <span className="font-mono-fig">{c.getValue<number>().toLocaleString('en-GB')}</span> },
  { id: 'auroc', header: 'AUROC', size: 85, accessorFn: (r) => r.auroc, cell: (c) => <span className="font-mono-fig font-bold">{f2(c.getValue<number>())}</span> },
  { id: 'ece', header: 'ECE', size: 85, accessorFn: (r) => r.ece, cell: (c) => <span className="font-mono-fig">{c.getValue<number>().toFixed(3)}</span> },
]

const BASELINE_COLS: ColumnDef<BaselineRow, unknown>[] = [
  {
    id: 'model',
    header: 'Model Architecture',
    size: 200,
    accessorFn: (r) => r.model,
    cell: (c) => {
      const val = c.getValue<string>()
      const isLead = val.toLowerCase().includes('xgboost') || val.toLowerCase().includes('chain')
      return (
        <span className="flex items-center gap-2">
          <span className={isLead ? 'font-bold text-[var(--color-brand)]' : 'font-medium'}>{val}</span>
          {isLead && (
            <span className="rounded-full bg-[var(--color-brand-light)] px-2 py-0.5 text-[10px] font-bold text-[var(--color-brand-dark)]">
              Cascade
            </span>
          )}
        </span>
      )
    },
  },
  { id: 'diabetes', header: 'Diabetes AUROC', size: 120, accessorFn: (r) => r.diabetes, cell: (c) => <span className="font-mono-fig">{f2(c.getValue<number>())}</span> },
  { id: 'hypertension', header: 'Hypertension AUROC', size: 140, accessorFn: (r) => r.hypertension, cell: (c) => <span className="font-mono-fig">{f2(c.getValue<number>())}</span> },
  { id: 'cvd', header: 'CVD AUROC', size: 110, accessorFn: (r) => r.cvd, cell: (c) => <span className="font-mono-fig">{f2(c.getValue<number>())}</span> },
]

export function EvidenceScreen() {
  const { mode, isMock } = useApp()
  const res = useResource<ModelCard>(`model:${mode}`, () => api.modelCard(mode))
  const card = res.data

  return (
    <div className="flex h-full min-h-0 flex-col gap-6 overflow-y-auto p-6">
      <PageHeader
        title="Model & evidence"
        subtitle={`Performance, calibration and subgroup results for the ${mode === 'strict' ? 'strict (leakage-free)' : 'full-feature'} model.`}
      />
      {res.loading && !card ? (
        <SkeletonRows rows={6} />
      ) : res.error || !card ? (
        <ErrorState message={res.error?.message ?? 'No model card available'} onRetry={res.reload} />
      ) : (
        <div className="anim-fade flex flex-col gap-6">
          {/* Clinical Validation Specification Panel */}
          <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-[var(--shadow-card)]">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border)] pb-3">
              <div className="flex items-center gap-2.5">
                <span className="h-2 w-2 rounded-full bg-[var(--color-brand)]" aria-hidden />
                <span className="text-[14px] font-bold text-[var(--color-text-primary)]">
                  Clinical Validation & Cohort Provenance
                </span>
                <span className="font-mono-fig text-[11px] font-semibold text-[var(--color-text-secondary)]">
                  v{card.model_version}
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-2)] px-3 py-0.5 font-mono-fig text-[11px] font-semibold uppercase tracking-wider text-[var(--color-text-secondary)]">
                  {mode === 'strict' ? 'Strict (Leakage-Free)' : 'Full-Feature'} Mode
                </span>
              </div>
            </div>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 text-[12px]">
              <div className="rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)]/50 p-3">
                <span className="eyebrow block mb-1">Architecture</span>
                <span className="font-semibold text-[var(--color-text-primary)]">Chained XGBoost + TreeSHAP</span>
                <span className="block mt-0.5 text-[11px] text-[var(--color-text-secondary)]">Multitask comorbidity cascade</span>
              </div>
              <div className="rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)]/50 p-3">
                <span className="eyebrow block mb-1">Cohort Derivation</span>
                <span className="font-semibold text-[var(--color-text-primary)]">NHANES 2005–2018</span>
                <span className="block mt-0.5 text-[11px] text-[var(--color-text-secondary)]">39,492 multi-ethnic adults</span>
              </div>
              <div className="rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)]/50 p-3">
                <span className="eyebrow block mb-1">Validation Split</span>
                <span className="font-semibold text-[var(--color-text-primary)]">Cycle J Held-Out</span>
                <span className="block mt-0.5 text-[11px] text-[var(--color-text-secondary)]">Stratified 5-fold cross-validation</span>
              </div>
              <div className="rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)]/50 p-3">
                <span className="eyebrow block mb-1">Calibration Method</span>
                <span className="font-semibold text-[var(--color-text-primary)]">Platt / Isotonic Scaling</span>
                <span className="block mt-0.5 text-[11px] text-[var(--color-text-secondary)]">Brier-score loss minimization</span>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-[var(--color-text-secondary)]">
            <p>
              Model version <span className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{card.model_version}</span>.
              {isMock ? ' Placeholder values for the interface demo.' : ' Every metric is shown with a 95% bootstrap confidence interval.'}
            </p>
            <span className="font-mono-fig text-[11px] font-medium text-[var(--color-text-secondary)]">
              Audited against HHS / FDA SaMD Good Machine Learning Practice
            </span>
          </div>

          <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {card.metrics.map((m) => {
              const isEce = m.label.toLowerCase().includes('ece') || m.label.toLowerCase().includes('calibration')
              return (
                <KpiCard
                  key={m.label}
                  label={m.label}
                  value={f2(m.value)}
                  sub={`95% CI ${f2(m.ci[0])}–${f2(m.ci[1])}`}
                  badge={isEce ? 'Target < 0.05' : 'Target > 0.75'}
                />
              )
            })}
          </div>

          <section aria-labelledby="cal" className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-6 shadow-[var(--shadow-card)]">
            <div className="mb-4 flex flex-wrap items-start justify-between gap-2 border-b border-[var(--color-border)] pb-3">
              <div>
                <h2 id="cal" className="font-display text-[16px] font-bold text-[var(--color-text-primary)]">
                  Calibration
                </h2>
                <p className="mt-0.5 text-[12px] text-[var(--color-text-secondary)]">
                  Reliability curve: observed event frequency plotted against predicted risk probability.
                </p>
              </div>
              <div className="flex items-center gap-4 text-[11px] text-[var(--color-text-secondary)]">
                <span className="flex items-center gap-1.5">
                  <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--color-border-strong)]" />
                  Ideal (45°)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[var(--color-brand)]" />
                  Observed model
                </span>
              </div>
            </div>
            <CalibrationChart points={card.calibration} />
            <div className="mt-4 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)]/40 p-3 text-[11px] text-[var(--color-text-secondary)] leading-relaxed">
              <span className="font-semibold text-[var(--color-text-primary)]">Clinical interpretation: </span>
              Points falling on the 45° diagonal indicate perfect calibration where predicted risk matches observed incidence. Deviations indicate under- or over-estimation.
            </div>
          </section>

          <section aria-labelledby="base" className="flex min-h-[220px] flex-col overflow-hidden rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] shadow-[var(--shadow-card)]">
            <div className="border-b border-[var(--color-border)] px-5 py-4">
              <h2 id="base" className="font-display text-[16px] font-bold text-[var(--color-text-primary)]">
                Comparison with baselines
              </h2>
              <p className="mt-0.5 text-[12px] text-[var(--color-text-secondary)]">
                Cross-validated discrimination (AUROC) against standard clinical baselines on the same held-out dataset.
              </p>
            </div>
            <DataTable label="Baselines" data={card.baselines} columns={BASELINE_COLS} minWidth={560} emptyTitle="No baselines" emptyHint="Baseline results appear after training." />
          </section>

          <section aria-labelledby="sub" className="flex min-h-[260px] flex-col overflow-hidden rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] shadow-[var(--shadow-card)]">
            <div className="border-b border-[var(--color-border)] px-5 py-4">
              <h2 id="sub" className="font-display text-[16px] font-bold text-[var(--color-text-primary)]">
                Subgroup performance
              </h2>
              <p className="mt-0.5 text-[12px] text-[var(--color-text-secondary)]">
                Stratified performance audit across demographic subsets to verify fairness and calibration parity.
              </p>
            </div>
            <DataTable label="Subgroups" data={card.subgroups} columns={SUBGROUP_COLS} minWidth={460} emptyTitle="No subgroup results" emptyHint="Subgroup results appear after evaluation." />
          </section>
        </div>
      )}
    </div>
  )
}
