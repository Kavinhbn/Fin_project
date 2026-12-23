import { useEffect, useRef, useState } from 'react'
import { api } from '../../api/client'
import { invalidate, useResource } from '../../api/cache'
import { EDUCATION_OPTIONS, RACE_ETHNICITY_OPTIONS } from '../../api/types'
import type { Assessment, Disease, PatientInput } from '../../api/types'
import { useApp } from '../../app/context'
import { ComorbidityGraph } from '../../charts/ComorbidityGraph'
import { DISEASE_LABEL, RiskRow } from '../../charts/RiskBar'
import { PathwayBar, ShapBars } from '../../charts/ShapBars'
import { Button } from '../../ui/Button'
import { useFeedback } from '../../ui/Feedback'
import { Drawer } from '../../ui/Modal'
import { TabShell, Tabs } from '../../ui/Layout'
import type { TabDef } from '../../ui/Layout'
import { EmptyState, ErrorState, RoleNotice, SkeletonRows } from '../../ui/States'
import { StatusBadge } from '../../ui/StatusBadge'
import { formatDate } from './format'

// ─── Detail drawer: Summary / Explanation / Note ───
type TabKey = 'summary' | 'explanation' | 'note'
const TABS: readonly TabDef<TabKey>[] = [
  { key: 'summary', label: 'Summary' },
  { key: 'explanation', label: 'Explanation' },
  { key: 'note', label: 'Clinical note' },
]
const DISEASES: readonly Disease[] = ['diabetes', 'hypertension', 'cvd']

export function DetailDrawer({ id, onClose }: { id: string | null; onClose: () => void }) {
  const { disclaimer } = useApp()
  return (
    <Drawer open={id !== null} onClose={onClose} title={id ? `Assessment ${id}` : 'Assessment'} wide>
      {/* The drawer covers the page strips, so the sign-off disclaimer is repeated here on every tab. */}
      <div role="note" className="border-b border-[var(--color-border)] bg-[var(--color-surface)] px-6 py-1.5 text-[11px] font-medium text-[var(--color-text-primary)]">{disclaimer}</div>
      {id && <DetailBody id={id} />}
    </Drawer>
  )
}

function DetailBody({ id }: { id: string }) {
  const { canWrite, me } = useApp()
  const res = useResource<Assessment>(`assessment:${id}`, () => api.getAssessment(id))
  const [tab, setTab] = useState<TabKey>('summary')

  if (res.loading && !res.data) return <SkeletonRows rows={7} />
  if (res.error || !res.data) return <ErrorState message={res.error?.message ?? 'Assessment not found'} onRetry={res.reload} />
  const a = res.data

  return (
    <TabShell
      bare
      header={
        <div className="pb-1">
          <div className="flex flex-wrap items-center gap-2.5 text-[12px]">
            <span className="rounded-md border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2.5 py-1 font-mono-fig font-semibold text-[var(--color-text-primary)]">
              Encounter {a.id}
            </span>
            <span className="rounded-md border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2.5 py-1 text-[var(--color-text-secondary)]">
              Created {formatDate(a.created_at)} by <span className="font-medium text-[var(--color-text-primary)]">{a.created_by}</span>
            </span>
            <span className="rounded-md border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2.5 py-1 text-[var(--color-text-secondary)]">
              Model <span className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{a.model_version}</span> ({a.mode === 'strict' ? 'Strict' : 'Full'})
            </span>
          </div>
          {!canWrite && <div className="-mx-6 mt-3"><RoleNotice>Signed in as {me.email} with a read-only role. Notes cannot be generated or reviewed.</RoleNotice></div>}
        </div>
      }
      tabs={<Tabs tabs={TABS} active={tab} onChange={setTab} />}
    >
      <div role="tabpanel" id={`panel-${tab}`} aria-labelledby={`tab-${tab}`} className="anim-fade p-6">
        {tab === 'summary' && <SummaryTab a={a} />}
        {tab === 'explanation' && <ExplanationTab a={a} />}
        {tab === 'note' && <NoteTab a={a} onChange={res.setData} />}
      </div>
    </TabShell>
  )
}

// ─── Summary ───
const BOOLEAN_LABELS: Partial<Record<keyof PatientInput, [string, string]>> = {
  smoker: ['Current or former smoker', 'Never smoked'],
  vigorous_activity: ['Yes', 'No'],
  family_history_heart_attack: ['Yes', 'No'],
  family_history_diabetes: ['Yes', 'No'],
}

const INPUT_ROWS: readonly { key: keyof PatientInput; label: string; unit: string; options?: readonly { value: number; label: string }[] }[] = [
  { key: 'age', label: 'Age', unit: 'y' }, { key: 'sex', label: 'Sex', unit: '' }, { key: 'bmi', label: 'BMI', unit: 'kg/m²' },
  { key: 'sbp', label: 'Systolic BP', unit: 'mmHg' }, { key: 'dbp', label: 'Diastolic BP', unit: 'mmHg' },
  { key: 'fasting_glucose', label: 'Fasting glucose', unit: 'mg/dL' }, { key: 'hba1c', label: 'HbA1c', unit: '%' },
  { key: 'total_cholesterol', label: 'Total cholesterol', unit: 'mg/dL' }, { key: 'hdl', label: 'HDL', unit: 'mg/dL' },
  { key: 'ldl', label: 'LDL', unit: 'mg/dL' }, { key: 'triglycerides', label: 'Triglycerides', unit: 'mg/dL' }, { key: 'smoker', label: 'Smoking', unit: '' },
  { key: 'race_ethnicity', label: 'Race / ethnicity', unit: '', options: RACE_ETHNICITY_OPTIONS },
  { key: 'education', label: 'Education', unit: '', options: EDUCATION_OPTIONS },
  { key: 'income_ratio', label: 'Income-to-poverty ratio', unit: '' },
  { key: 'vigorous_activity', label: 'Vigorous activity', unit: '' },
  { key: 'family_history_heart_attack', label: 'Relative had a heart attack', unit: '' },
  { key: 'family_history_diabetes', label: 'Relative has diabetes', unit: '' },
  { key: 'pulse', label: 'Pulse rate', unit: 'bpm' }, { key: 'creatinine', label: 'Creatinine', unit: 'mg/dL' },
  { key: 'uric_acid', label: 'Uric acid', unit: 'mg/dL' }, { key: 'alt', label: 'ALT', unit: 'U/L' },
  { key: 'ast', label: 'AST', unit: 'U/L' }, { key: 'ggt', label: 'GGT', unit: 'U/L' },
  { key: 'albumin', label: 'Serum albumin', unit: 'g/dL' }, { key: 'bun', label: 'Blood urea nitrogen', unit: 'mg/dL' },
  { key: 'wbc', label: 'White blood cells', unit: '×1000/µL' }, { key: 'hemoglobin', label: 'Haemoglobin', unit: 'g/dL' },
  { key: 'platelets', label: 'Platelets', unit: '×1000/µL' }, { key: 'rdw', label: 'RDW', unit: '%' },
  { key: 'urine_acr', label: 'Urine albumin/creatinine', unit: 'mg/g' },
]

const ANTHRO_KEYS: (keyof PatientInput)[] = ['age', 'sex', 'bmi', 'sbp', 'dbp']
const METABOLIC_KEYS: (keyof PatientInput)[] = ['fasting_glucose', 'hba1c', 'total_cholesterol', 'hdl', 'ldl', 'triglycerides']
const LIFESTYLE_KEYS: (keyof PatientInput)[] = ['smoker', 'race_ethnicity', 'education', 'income_ratio', 'vigorous_activity']
const EXTENDED_KEYS: (keyof PatientInput)[] = ['family_history_heart_attack', 'family_history_diabetes', 'pulse', 'creatinine', 'uric_acid', 'alt', 'ast', 'ggt', 'albumin', 'bun', 'wbc', 'hemoglobin', 'platelets', 'rdw', 'urine_acr']

function showValue(key: keyof PatientInput, v: PatientInput[keyof PatientInput], unit: string, options?: readonly { value: number; label: string }[]): string {
  if (v === null) return 'Not provided'
  if (typeof v === 'boolean') {
    const [yes, no] = BOOLEAN_LABELS[key] ?? ['Yes', 'No']
    return v ? yes : no
  }
  if (options && typeof v === 'number') return options.find((o) => o.value === v)?.label ?? String(v)
  return unit ? `${v} ${unit}` : String(v)
}

function SummaryTab({ a }: { a: Assessment }) {
  return (
    <div className="flex flex-col gap-6">
      {a.pregnancy_note && (
        <section role="status" aria-labelledby="pregnancy" className="rounded-xl border border-[var(--color-warning)] bg-[var(--color-warning-bg)] p-4 shadow-xs">
          <h3 id="pregnancy" className="text-[12px] font-bold text-[var(--color-text-primary)]">Not validated in pregnancy</h3>
          <p className="mt-1 text-[12px] text-[var(--color-text-primary)]">{a.pregnancy_note}</p>
        </section>
      )}
      {a.completeness_note && (
        <section role="status" aria-labelledby="blank-inputs" className="rounded-xl border border-[var(--color-warning)] bg-[var(--color-warning-bg)] p-4 shadow-xs">
          <h3 id="blank-inputs" className="text-[12px] font-bold text-[var(--color-text-primary)]">Incomplete record: read the “uncertain” flag with care</h3>
          <p className="mt-1 text-[12px] text-[var(--color-text-primary)]">{a.completeness_note}</p>
          <p className="mt-1 text-[12px] text-[var(--color-text-primary)]"><span className="font-medium">Left blank:</span> {(a.blank_input_groups ?? []).join('; ')}.</p>
        </section>
      )}
      <section aria-labelledby="sum-risk" className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs">
        <h3 id="sum-risk" className="eyebrow mb-2">Estimated risk</h3>
        <div className="divide-y divide-[var(--color-border)]">{DISEASES.map((d) => <RiskRow key={d} disease={d} risk={a.risks[d]} />)}</div>
      </section>
      {a.screening && Object.keys(a.screening).length > 0 && (
        <section aria-labelledby="sum-screening" className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs">
          <h3 id="sum-screening" className="eyebrow mb-2">Screening estimate: not yet diagnosed</h3>
          <ul className="divide-y divide-[var(--color-border)]">
            {(['diabetes', 'hypertension'] as const).filter((d) => a.screening?.[d] !== undefined).map((d) => (
              <li key={d} className="flex items-baseline justify-between gap-4 py-2 text-[13px]">
                <span className="font-medium text-[var(--color-text-primary)]">{DISEASE_LABEL[d]}</span>
                <span className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{Math.round((a.screening?.[d] ?? 0) * 100)}%</span>
              </li>
            ))}
          </ul>
          {a.screening_note && <p className="mt-2 text-[12px] text-[var(--color-text-secondary)]">{a.screening_note}</p>}
        </section>
      )}
      <section aria-labelledby="sum-cascade" className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs">
        <h3 id="sum-cascade" className="eyebrow mb-3">Disease cascade</h3>
        <ComorbidityGraph pathways={a.cvd_pathways} />
      </section>
      <section aria-labelledby="sum-input" className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs">
        <div className="flex items-center justify-between mb-4 border-b border-[var(--color-border)] pb-2.5">
          <h3 id="sum-input" className="eyebrow">Patient Biomarkers & Clinical Inputs</h3>
          <span className="font-mono-fig text-[11px] font-medium text-[var(--color-text-secondary)]">NHANES Protocol</span>
        </div>
        <div className="space-y-4">
          <div>
            <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)] mb-2">Anthropometrics & Hemodynamics</div>
            <dl className="grid grid-cols-1 gap-x-8 gap-y-1 sm:grid-cols-2">
              {INPUT_ROWS.filter((r) => ANTHRO_KEYS.includes(r.key)).map((r) => (
                <div key={r.key} className="flex justify-between items-center gap-4 border-b border-[var(--color-border)] py-1.5 px-2 text-[12px] rounded-md transition-colors hover:bg-[var(--color-surface-2)]">
                  <dt className="text-[var(--color-text-secondary)] font-medium">{r.label}</dt>
                  <dd className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{showValue(r.key, a.input[r.key], r.unit, r.options)}</dd>
                </div>
              ))}
            </dl>
          </div>
          <div>
            <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)] mb-2">Glycemic & Lipid Panel</div>
            <dl className="grid grid-cols-1 gap-x-8 gap-y-1 sm:grid-cols-2">
              {INPUT_ROWS.filter((r) => METABOLIC_KEYS.includes(r.key)).map((r) => (
                <div key={r.key} className="flex justify-between items-center gap-4 border-b border-[var(--color-border)] py-1.5 px-2 text-[12px] rounded-md transition-colors hover:bg-[var(--color-surface-2)]">
                  <dt className="text-[var(--color-text-secondary)] font-medium">{r.label}</dt>
                  <dd className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{showValue(r.key, a.input[r.key], r.unit, r.options)}</dd>
                </div>
              ))}
            </dl>
          </div>
          <div>
            <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)] mb-2">Lifestyle & Socioeconomic Covariates</div>
            <dl className="grid grid-cols-1 gap-x-8 gap-y-1 sm:grid-cols-2">
              {INPUT_ROWS.filter((r) => LIFESTYLE_KEYS.includes(r.key)).map((r) => (
                <div key={r.key} className="flex justify-between items-center gap-4 border-b border-[var(--color-border)] py-1.5 px-2 text-[12px] rounded-md transition-colors hover:bg-[var(--color-surface-2)]">
                  <dt className="text-[var(--color-text-secondary)] font-medium">{r.label}</dt>
                  <dd className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{showValue(r.key, a.input[r.key], r.unit, r.options)}</dd>
                </div>
              ))}
            </dl>
          </div>
          <div>
            <div className="text-[11px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)] mb-2">Family History & Routine Lab Panel</div>
            <dl className="grid grid-cols-1 gap-x-8 gap-y-1 sm:grid-cols-2">
              {INPUT_ROWS.filter((r) => EXTENDED_KEYS.includes(r.key)).map((r) => (
                <div key={r.key} className="flex justify-between items-center gap-4 border-b border-[var(--color-border)] py-1.5 px-2 text-[12px] rounded-md transition-colors hover:bg-[var(--color-surface-2)]">
                  <dt className="text-[var(--color-text-secondary)] font-medium">{r.label}</dt>
                  <dd className="font-mono-fig font-semibold text-[var(--color-text-primary)]">{showValue(r.key, a.input[r.key], r.unit, r.options)}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </section>
    </div>
  )
}

// ─── Explanation ───
function ExplanationTab({ a }: { a: Assessment }) {
  return (
    <div className="flex flex-col gap-6">
      {DISEASES.map((d) => (
        <section key={d} aria-labelledby={`exp-${d}`} className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs transition-shadow duration-150 hover:shadow-sm">
          <h3 id={`exp-${d}`} className="font-display mb-3 text-[16px] font-bold text-[var(--color-text-primary)]">{DISEASE_LABEL[d]}</h3>
          <ShapBars explanation={a.explanation[d]} />
          {d === 'cvd' && (
            <div className="mt-6 border-t border-[var(--color-border)] pt-4">
              <div className="eyebrow mb-3">Where the CVD estimate comes from</div>
              <PathwayBar pathways={a.cvd_pathways} />
            </div>
          )}
        </section>
      ))}
    </div>
  )
}

// ─── Note ───

// Says who actually wrote the note. A timeout/outage silently falls back to the template writer on
// the server, so the badge reads the stored `writer`, not whether an LLM happens to be configured.
function WriterBadge({ writer }: { writer: string | undefined }) {
  const llm = writer?.match(/^(groq|nvidia):(.+)$/)
  if (llm) {
    return (
      <>
        <StatusBadge status="ai_generated" />
        <span className="font-mono-fig text-[11px] text-[var(--color-text-secondary)]">{llm[2]}</span>
      </>
    )
  }
  if (writer === 'template-fallback') return <StatusBadge status="writer_fallback" />
  if (writer === 'mock') return <StatusBadge status="writer_mock" />
  return <StatusBadge status="writer_template" />
}
function NoteTab({ a, onChange }: { a: Assessment; onChange: (next: Assessment) => void }) {
  const { canWrite } = useApp()
  const { toast, confirm } = useFeedback()
  const [busy, setBusy] = useState<'note' | 'review' | null>(null)
  const articleRef = useRef<HTMLElement>(null)
  const focusArticle = useRef(false)

  // The action buttons unmount when the note appears / is reviewed; move focus to the note.
  useEffect(() => {
    if (focusArticle.current && articleRef.current) {
      focusArticle.current = false
      articleRef.current.focus()
    }
  })

  const generate = async () => {
    setBusy('note')
    try {
      const next = await api.generateNote(a.id)
      invalidate('assessments:')
      invalidate('audit')
      focusArticle.current = true
      onChange(next)
    } catch (e) {
      toast(e instanceof Error ? e.message : 'Could not generate the note', 'error')
    } finally {
      setBusy(null)
    }
  }

  const review = async () => {
    if (!a.note) return
    const ok = await confirm({
      title: 'Mark note as reviewed?',
      body: 'This records that a licensed physician has reviewed the note. It does not change the estimates.',
      confirmLabel: 'Mark reviewed',
    })
    if (!ok) return
    // Pending state: the badge stays "Awaiting review" and the button shows loading until the server confirms.
    setBusy('review')
    try {
      const next = await api.markReviewed(a.id, a.version)
      invalidate('assessments:')
      invalidate('audit')
      focusArticle.current = true
      onChange(next)
    } catch (e) {
      toast(e instanceof Error ? e.message : 'Could not save the review', 'error')
    } finally {
      setBusy(null)
    }
  }

  if (!a.note) {
    return (
      <EmptyState
        title="No clinical note yet"
        hint={canWrite ? 'Generate a draft note from the estimates and the strongest drivers. Every claim is checked against the model output.' : 'Notes can be generated by clinicians. Your role is read-only.'}
        action={canWrite ? <Button variant="primary" loading={busy === 'note'} onClick={() => void generate()}>Generate note</Button> : undefined}
      />
    )
  }
  const { note } = a
  return (
    <article ref={articleRef} tabIndex={-1} aria-label="Clinical note" className="flex flex-col gap-6 outline-none">
      {/* Consultation Summary Banner */}
      <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--color-border)] pb-3">
          <div>
            <div className="eyebrow">Clinical Encounter Note</div>
            <div className="text-[13px] font-bold text-[var(--color-text-primary)]">Automated Consultation Draft</div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <WriterBadge writer={note.writer} />
            <StatusBadge status={note.verifier.flagged.length ? 'flagged' : 'passed'} />
            <StatusBadge status={note.reviewed_by ? 'reviewed' : 'awaiting_review'} />
          </div>
        </div>
        <div className="mt-3.5 flex items-center gap-3">
          <div className="h-2 w-32 overflow-hidden rounded-full bg-[var(--color-bg)] border border-[var(--color-border)] shadow-inner" role="img" aria-label={`${note.verifier.passed} of ${note.verifier.checked} claims verified`}>
            <div
              key={note.generated_at}
              className="h-full rounded-full bg-gradient-to-r from-[var(--color-approved)] to-[#059669] shadow-[0_0_6px_rgba(16,185,129,0.3)]"
              style={{
                width: `${note.verifier.checked ? (note.verifier.passed / note.verifier.checked) * 100 : 0}%`,
                animation: 'verifier-fill 700ms var(--ease-out)',
              }}
            />
          </div>
          <span className="font-mono-fig text-[11px] font-medium text-[var(--color-text-secondary)]">{note.verifier.passed} of {note.verifier.checked} claims verified · {formatDate(note.generated_at)}</span>
        </div>
      </div>

      {note.verifier.flagged.length > 0 && (
        <section role="alert" aria-labelledby="flagged" className="rounded-xl border border-[var(--color-warning)] bg-[var(--color-warning-bg)] p-4 shadow-xs">
          <h3 id="flagged" className="text-[12px] font-bold text-[var(--color-text-primary)]">Claims that did not match the model output</h3>
          <ul className="mt-2 flex flex-col gap-2 text-[12px] text-[var(--color-text-primary)]">
            {note.verifier.flagged.map((f) => <li key={f.claim}><span className="font-medium">“{f.claim}”</span> {f.reason}</li>)}
          </ul>
        </section>
      )}

      {note.sections.map((s) => (
        <section key={s.title} className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-5 shadow-xs border-l-4 border-l-[var(--color-brand)]">
          <h3 className="eyebrow mb-2">{s.title}</h3>
          <p className="text-[13px] leading-relaxed text-[var(--color-text-primary)]">{s.body}</p>
        </section>
      ))}

      {/* Physician Attestation Card */}
      <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <span className="eyebrow block mb-1">Physician Attestation</span>
            {note.reviewed_by ? (
              <span className="text-[12px] font-semibold text-[var(--color-text-primary)]">
                Reviewed by {note.reviewed_by}
              </span>
            ) : (
              <span className="text-[12px] text-[var(--color-text-secondary)]">
                Awaiting clinical sign-off per institutional protocol
              </span>
            )}
          </div>
          {canWrite && !note.reviewed_by && (
            <Button variant="primary" loading={busy === 'review'} onClick={() => void review()}>
              Mark reviewed
            </Button>
          )}
        </div>
      </div>

      <p className="text-[11px] text-[var(--color-text-secondary)]">{a.disclaimer}</p>
    </article>
  )
}
