import { cx } from './cx'

// ─── KpiCard ───
interface KpiCardProps {
  label: string
  value: string
  sub?: string
  badge?: string
  progress?: number
  className?: string
}

export function KpiCard({ label, value, sub, badge, progress, className }: KpiCardProps) {
  return (
    <div className={cx('card-lift rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-[var(--shadow-card)] transition-all duration-150 hover:border-[var(--color-brand)]/40 hover:shadow-[var(--shadow-md)]', className)}>
      <div className="flex items-center justify-between gap-2">
        <div className="eyebrow">{label}</div>
        {badge && (
          <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2 py-0.5 font-mono-fig text-[10px] font-semibold text-[var(--color-text-secondary)]">
            {badge}
          </span>
        )}
      </div>
      <div className="font-display mt-2.5 text-[32px] font-bold leading-none tracking-tight text-[var(--color-text-primary)] font-mono-fig">{value}</div>
      {sub && <div className="mt-2 text-[12px] text-[var(--color-text-secondary)] font-mono-fig">{sub}</div>}
      {progress !== undefined && (
        <div className="mt-3.5 h-1.5 w-full overflow-hidden rounded-full bg-[var(--color-bg)]" role="presentation">
          <div
            className="h-full rounded-full bg-[var(--color-brand)] transition-[width] duration-700 ease-[var(--ease-out)]"
            style={{ width: `${Math.round(Math.min(1, Math.max(0, progress)) * 100)}%` }}
          />
        </div>
      )}
    </div>
  )
}
