import type { CvdPathways } from '../api/types'

// ─── ComorbidityGraph: shared risk factors -> Diabetes, Hypertension -> CVD (edge width = share) ───
export function ComorbidityGraph({ pathways }: { pathways: CvdPathways }) {
  const w = (share: number): number => 1.5 + share * 8
  return (
    <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
      <svg viewBox="0 0 520 190" role="img" aria-label="Disease cascade: shared risk factors feed diabetes and hypertension, which both feed cardiovascular disease" className="w-full max-w-[520px]">
        <defs>
          <filter id="nodeShadow" x="-10%" y="-10%" width="120%" height="130%">
            <feDropShadow dx="0" dy="2" stdDeviation="3" floodColor="rgba(15,23,42,0.06)" />
          </filter>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--color-text-secondary)" />
          </marker>
          <marker id="arrow-brand" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0 1 L9 5 L0 9 z" fill="var(--color-brand)" />
          </marker>
        </defs>
        <g stroke="var(--color-border-strong)" fill="none" markerEnd="url(#arrow)">
          <path d="M130 60 L200 40" strokeWidth={1.5} />
          <path d="M130 130 L200 150" strokeWidth={1.5} />
        </g>
        <g stroke="var(--color-brand)" fill="none" markerEnd="url(#arrow-brand)">
          <path d="M330 40 L400 80" strokeWidth={w(pathways.via_diabetes)} strokeOpacity={0.85} />
          <path d="M330 150 L400 110" strokeWidth={w(pathways.via_hypertension)} strokeOpacity={0.85} />
          <path d="M130 95 L400 95" strokeWidth={w(pathways.direct)} strokeDasharray="4 4" stroke="var(--color-text-secondary)" markerEnd="url(#arrow)" />
        </g>
        <Node x={10} y={70} w={120} label="Shared risk factors" sub="age, BMI, lipids" />
        <Node x={200} y={15} w={130} label="Diabetes" />
        <Node x={200} y={125} w={130} label="Hypertension" />
        <Node x={400} y={70} w={110} label="CVD" isTerminal />
        <g>
          <rect x={358} y={40} width={38} height={18} rx={4} fill="var(--color-surface)" stroke="var(--color-border)" />
          <text x={377} y={53} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-primary)" fontFamily="var(--font-mono)">{Math.round(pathways.via_diabetes * 100)}%</text>
        </g>
        <g>
          <rect x={358} y={136} width={38} height={18} rx={4} fill="var(--color-surface)" stroke="var(--color-border)" />
          <text x={377} y={149} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-primary)" fontFamily="var(--font-mono)">{Math.round(pathways.via_hypertension * 100)}%</text>
        </g>
        <g>
          <rect x={226} y={78} width={76} height={18} rx={4} fill="var(--color-surface)" stroke="var(--color-border)" />
          <text x={264} y={91} textAnchor="middle" fontSize="10" fontWeight="600" fill="var(--color-text-secondary)" fontFamily="var(--font-mono)">direct {Math.round(pathways.direct * 100)}%</text>
        </g>
      </svg>
    </div>
  )
}

function Node({ x, y, w, label, sub, isTerminal }: { x: number; y: number; w: number; label: string; sub?: string; isTerminal?: boolean }) {
  return (
    <g filter="url(#nodeShadow)">
      <rect
        x={x}
        y={y}
        width={w}
        height={50}
        rx={10}
        fill={isTerminal ? 'var(--color-brand-light)' : 'var(--color-surface)'}
        stroke={isTerminal ? 'var(--color-brand)' : 'var(--color-border-strong)'}
        strokeWidth={isTerminal ? 1.5 : 1}
      />
      <text x={x + w / 2} y={y + (sub ? 22 : 30)} textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--color-text-primary)" fontFamily="var(--font-body)">{label}</text>
      {sub && <text x={x + w / 2} y={y + 38} textAnchor="middle" fontSize="10" fill="var(--color-text-secondary)" fontFamily="var(--font-body)">{sub}</text>}
    </g>
  )
}
