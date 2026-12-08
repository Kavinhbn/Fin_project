import type { CvdPathways, DiseaseExplanation, Driver } from '../api/types'

// ─── ShapBars: top positive / negative drivers; direction is stated in text, not only colour ───
function DriverRow({ driver, max }: { driver: Driver; max: number }) {
  const up = driver.contribution > 0
  const width = max === 0 ? 0 : (Math.abs(driver.contribution) / max) * 100
  return (
    <li className="group grid grid-cols-[minmax(150px,1fr)_2fr_100px] items-center gap-3 rounded-lg px-2 py-1.5 -mx-2 text-[12px] transition-colors duration-100 hover:bg-[var(--color-surface-2)]">
      <div className="min-w-0">
        <div className="truncate font-semibold text-[var(--color-text-primary)]">{driver.feature}</div>
        <div className="font-mono-fig truncate text-[11px] text-[var(--color-text-secondary)]">{driver.value}</div>
      </div>
      <div className="h-2.5 overflow-hidden rounded-full bg-[var(--color-bg)] shadow-inner" aria-hidden>
        <div
          className="h-full rounded-full transition-all duration-500 ease-[var(--ease-out)]"
          style={{
            width: `${width}%`,
            background: up ? 'linear-gradient(90deg, var(--color-brand), #0c668d)' : 'var(--color-border-strong)',
            boxShadow: up ? '0 0 6px rgba(11,79,108,0.2)' : undefined,
          }}
        />
      </div>
      <div className="font-mono-fig whitespace-nowrap text-right font-medium text-[var(--color-text-primary)]">
        <span className={up ? 'text-[var(--color-text-primary)]' : 'text-[var(--color-text-secondary)]'}>
          {up ? 'raises ' : 'lowers '}
        </span>
        <span className="font-bold">{Math.abs(driver.contribution).toFixed(1)}</span> pts
      </div>
    </li>
  )
}

export function ShapBars({ explanation }: { explanation: DiseaseExplanation }) {
  const all = [...explanation.positive, ...explanation.negative]
  const max = Math.max(0, ...all.map((d) => Math.abs(d.contribution)))
  return (
    <div>
      <p className="mb-4 text-[11px] text-[var(--color-text-secondary)] leading-relaxed">
        Contribution to the estimated probability, in percentage points (pts), versus a typical adult. Only inputs you provided are listed.
      </p>
      <div className="grid gap-6 md:grid-cols-2">
        <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
          <div className="eyebrow mb-2 flex items-center justify-between pb-1 border-b border-[var(--color-border)]">
            <span>Raises risk (top 3)</span>
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-brand)]" />
          </div>
          {explanation.positive.length ? <ul className="flex flex-col gap-0.5">{explanation.positive.map((d) => <DriverRow key={d.feature} driver={d} max={max} />)}</ul> : <p className="py-2 text-[12px] text-[var(--color-text-secondary)]">No factor raises this risk.</p>}
        </div>
        <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
          <div className="eyebrow mb-2 flex items-center justify-between pb-1 border-b border-[var(--color-border)]">
            <span>Lowers risk (top 3)</span>
            <span className="h-1.5 w-1.5 rounded-full bg-[var(--color-border-strong)]" />
          </div>
          {explanation.negative.length ? <ul className="flex flex-col gap-0.5">{explanation.negative.map((d) => <DriverRow key={d.feature} driver={d} max={max} />)}</ul> : <p className="py-2 text-[12px] text-[var(--color-text-secondary)]">No factor lowers this risk.</p>}
        </div>
      </div>
    </div>
  )
}

// ─── Pathway split for CVD: direct vs via diabetes vs via hypertension (model-based) ───
const PATHS = [
  { key: 'direct', label: 'Direct', fill: 'var(--color-brand-dark)' },
  { key: 'via_diabetes', label: 'Through diabetes', fill: 'var(--color-brand)' },
  { key: 'via_hypertension', label: 'Through hypertension', fill: 'var(--color-sky)' },
] as const

export function PathwayBar({ pathways }: { pathways: CvdPathways }) {
  return (
    <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
      <div className="flex h-3.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)] p-0.5 border border-[var(--color-border)] shadow-inner" role="img" aria-label={PATHS.map((p) => `${p.label} ${Math.round(pathways[p.key] * 100)} percent`).join(', ')}>
        {PATHS.map((p) => <div key={p.key} className="h-full rounded-xs transition-all duration-500 first:rounded-l-full last:rounded-r-full" style={{ width: `${pathways[p.key] * 100}%`, background: p.fill }} />)}
      </div>
      <ul className="mt-3.5 flex flex-wrap gap-x-6 gap-y-2 text-[12px]">
        {PATHS.map((p) => (
          <li key={p.key} className="flex items-center gap-2 rounded-full border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2.5 py-1 text-[var(--color-text-primary)]">
            <span aria-hidden className="h-2 w-2 rounded-full" style={{ background: p.fill }} />
            <span className="font-medium">{p.label}</span>
            <span className="font-mono-fig font-bold text-[var(--color-text-primary)]">{Math.round(pathways[p.key] * 100)}%</span>
          </li>
        ))}
      </ul>
      <p className="mt-2.5 text-[11px] text-[var(--color-text-secondary)]">Model-based decomposition of the CVD estimate, not proof of causation.</p>
    </div>
  )
}
