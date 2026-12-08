import type { Disease, DiseaseRisk } from '../api/types'
import { StatusBadge } from '../ui/StatusBadge'

// ─── RiskBar: name, monospace probability, plain bar, level badge (never colour alone) ───
export const DISEASE_LABEL: Record<Disease, string> = {
  diabetes: 'Diabetes',
  hypertension: 'Hypertension',
  cvd: 'Cardiovascular disease',
}

export function RiskRow({ disease, risk }: { disease: Disease; risk: DiseaseRisk }) {
  const pct = Math.round(risk.probability * 100)
  const interval = risk.ci ? risk.ci.map((v) => Math.round(v * 100)) : null
  return (
    <div className="group flex flex-col gap-2 rounded-xl p-2.5 -mx-2.5 transition-colors duration-150 hover:bg-[var(--color-surface-2)]" data-testid={`risk-${disease}`}>
      <div className="flex items-baseline justify-between gap-3">
        <span className="text-[13px] font-bold text-[var(--color-text-primary)]">{DISEASE_LABEL[disease]}</span>
        <span className="flex items-center gap-1.5">
          <StatusBadge status={risk.level} />
          {risk.uncertain && risk.level !== 'uncertain' && <StatusBadge status="uncertain" />}
        </span>
      </div>
      <div className="flex items-center gap-3">
        <div className="relative h-2.5 flex-1 overflow-hidden rounded-full bg-[var(--color-bg)] shadow-inner" role="img" aria-label={`${DISEASE_LABEL[disease]} probability ${pct} percent${interval ? `, interval ${interval[0]} to ${interval[1]} percent` : ""}`}>
          <div
            className="absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-[var(--color-brand)] to-[#0c668d] shadow-[0_0_8px_rgba(11,79,108,0.25)] transition-[width] duration-700 ease-[var(--ease-out)]"
            style={{ width: `${pct}%` }}
          />
        </div>
        <span className="font-mono-fig w-12 text-right text-[14px] font-bold text-[var(--color-text-primary)]">{pct}%</span>
      </div>
      {interval && (
        <div className="font-mono-fig flex items-center gap-1.5 text-[11px] text-[var(--color-text-secondary)]">
          <span className="h-1 w-1 rounded-full bg-[var(--color-text-secondary)]" aria-hidden />
          <span>Interval {interval[0]}–{interval[1]}%</span>
        </div>
      )}
    </div>
  )
}
