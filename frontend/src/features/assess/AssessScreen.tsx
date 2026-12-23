import { useState } from 'react'
import { api } from '../../api/client'
import { RANGES, validateInput } from '../../api/ranges'
import { ApiError, EDUCATION_OPTIONS, RACE_ETHNICITY_OPTIONS } from '../../api/types'
import type { Assessment, Disease, FeatureMode, PatientInput } from '../../api/types'
import { invalidate } from '../../api/cache'
import { PageHeader } from '../../app/PageHeader'
import { useApp } from '../../app/context'
import { DISEASE_LABEL, RiskRow } from '../../charts/RiskBar'
import { Button } from '../../ui/Button'
import { Field } from '../../ui/Field'
import type { FieldSchema } from '../../ui/Field'
import { useFeedback } from '../../ui/Feedback'
import { SplitPane } from '../../ui/Layout'
import { EmptyState, RoleNotice, SkeletonRows } from '../../ui/States'

// ─── Form schema (one generic renderer) ───
const range = (k: keyof typeof RANGES): string => `${RANGES[k][0]}–${RANGES[k][1]}`

// Every `help` string here is the short, plain-language explanation also shown in full (with
// a "why it matters" line) on the Help & glossary page — see features/help/content.ts.
const SCHEMA: readonly FieldSchema[] = [
  { kind: 'number', name: 'age', label: 'Age', unit: 'years', hint: range('age'), required: true },
  { kind: 'radio', name: 'sex', label: 'Sex', required: true, options: [{ value: 'female', label: 'Female' }, { value: 'male', label: 'Male' }] },
  { kind: 'number', name: 'bmi', label: 'BMI', unit: 'kg/m²', hint: range('bmi'), required: true, help: 'Body Mass Index — a simple number from weight and height that estimates body fat.' },
  { kind: 'number', name: 'sbp', label: 'Systolic BP', unit: 'mmHg', hint: range('sbp'), help: 'The top (higher) number in a blood pressure reading — the pressure when the heart beats.' },
  { kind: 'number', name: 'dbp', label: 'Diastolic BP', unit: 'mmHg', hint: range('dbp'), help: 'The bottom (lower) number in a blood pressure reading — the pressure when the heart rests between beats.' },
  { kind: 'number', name: 'fasting_glucose', label: 'Fasting glucose', unit: 'mg/dL', hint: range('fasting_glucose'), help: 'Blood sugar level measured after not eating for several hours (usually overnight).' },
  { kind: 'number', name: 'hba1c', label: 'HbA1c', unit: '%', hint: range('hba1c'), help: 'A blood test showing average blood sugar over the past 2–3 months, not just right now.' },
  { kind: 'number', name: 'total_cholesterol', label: 'Total cholesterol', unit: 'mg/dL', hint: range('total_cholesterol'), help: 'The overall amount of cholesterol (a fat-like substance) in the blood.' },
  { kind: 'number', name: 'hdl', label: 'HDL', unit: 'mg/dL', hint: range('hdl'), help: 'The "good" cholesterol — it helps clear other cholesterol out of the blood. Low HDL raises risk.' },
  { kind: 'number', name: 'ldl', label: 'LDL', unit: 'mg/dL', hint: range('ldl'), help: 'The "bad" cholesterol — the kind that builds up in artery walls.' },
  { kind: 'number', name: 'triglycerides', label: 'Triglycerides', unit: 'mg/dL', hint: range('triglycerides'), help: 'Another type of fat carried in the blood, separate from cholesterol.' },
  { kind: 'radio', name: 'smoker', label: 'Smoking', options: [{ value: 'yes', label: 'Current or former smoker' }, { value: 'no', label: 'Never smoked' }, { value: '', label: 'Unknown' }] },
]

// Optional fields not part of a routine checkup, but that measurably improve model accuracy
// when available (see PROJECT_PLAN.md). Never required.
const OPTIONAL_SCHEMA: readonly FieldSchema[] = [
  { kind: 'radio', name: 'race_ethnicity', label: 'Race / ethnicity', help: 'From the checkup record. Including it measurably improves the model\'s accuracy on the population it was trained on.', options: [{ value: '', label: 'Prefer not to say' }, ...RACE_ETHNICITY_OPTIONS.map((o) => ({ value: String(o.value), label: o.label }))] },
  { kind: 'radio', name: 'education', label: 'Education', help: 'Highest level of school completed. Correlates with lifestyle and healthcare-access patterns linked to risk.', options: [{ value: '', label: 'Prefer not to say' }, ...EDUCATION_OPTIONS.map((o) => ({ value: String(o.value), label: o.label }))] },
  { kind: 'number', name: 'income_ratio', label: 'Income-to-poverty ratio', hint: `${RANGES.income_ratio[0]}–${RANGES.income_ratio[1]}, higher is wealthier`, help: 'Household income compared to the poverty line — 1.0 means exactly at the line, higher means wealthier. Capped at 5.' },
  { kind: 'radio', name: 'vigorous_activity', label: 'Regular vigorous activity', help: 'Regularly doing hard exercise — the kind that gets you breathing heavily (running, heavy lifting, fast cycling).', options: [{ value: 'yes', label: 'Yes' }, { value: 'no', label: 'No' }, { value: '', label: 'Unknown' }] },
]

// Family history and a routine lab panel (blood chemistry, blood count, urine albumin). Never required. They
// add the largest accuracy gain of any optional input (see reports/input_ablation.json). Kidney and liver
// markers partly reflect disease that is already present, so they help detect current status.
const YES_NO_UNKNOWN = [{ value: 'yes', label: 'Yes' }, { value: 'no', label: 'No' }, { value: '', label: 'Unknown' }] as const
const EXTENDED_SCHEMA: readonly FieldSchema[] = [
  { kind: 'radio', name: 'family_history_heart_attack', label: 'Close relative had a heart attack', help: 'A parent, brother or sister who had a heart attack.', options: YES_NO_UNKNOWN },
  { kind: 'radio', name: 'family_history_diabetes', label: 'Close relative has diabetes', help: 'A parent, brother or sister with diabetes.', options: YES_NO_UNKNOWN },
  { kind: 'number', name: 'pulse', label: 'Pulse rate', unit: 'bpm', hint: range('pulse'), help: 'Resting heart rate, measured with the blood pressure.' },
  { kind: 'number', name: 'creatinine', label: 'Creatinine', unit: 'mg/dL', hint: range('creatinine'), help: 'A waste product the kidneys filter out; higher values can mean the kidneys are under strain.' },
  { kind: 'number', name: 'uric_acid', label: 'Uric acid', unit: 'mg/dL', hint: range('uric_acid'), help: 'A blood waste product linked to gout, kidney function and blood pressure.' },
  { kind: 'number', name: 'alt', label: 'ALT', unit: 'U/L', hint: range('alt'), help: 'A liver enzyme; raised levels are often linked to fat in the liver, which goes with diabetes.' },
  { kind: 'number', name: 'ast', label: 'AST', unit: 'U/L', hint: range('ast'), help: 'Another liver enzyme, usually read together with ALT.' },
  { kind: 'number', name: 'ggt', label: 'GGT', unit: 'U/L', hint: range('ggt'), help: 'A liver and bile-duct enzyme, sensitive to fat in the liver and to alcohol.' },
  { kind: 'number', name: 'albumin', label: 'Serum albumin', unit: 'g/dL', hint: range('albumin'), help: 'The main protein in blood plasma, measured in the blood (not the urine).' },
  { kind: 'number', name: 'bun', label: 'Blood urea nitrogen', unit: 'mg/dL', hint: range('bun'), help: 'Another kidney-filtered waste product (BUN).' },
  { kind: 'number', name: 'wbc', label: 'White blood cells', unit: '×1000/µL', hint: range('wbc'), help: 'Infection-fighting cells; slightly raised counts go with long-term inflammation.' },
  { kind: 'number', name: 'hemoglobin', label: 'Haemoglobin', unit: 'g/dL', hint: range('hemoglobin'), help: 'The oxygen-carrying protein in red blood cells.' },
  { kind: 'number', name: 'platelets', label: 'Platelets', unit: '×1000/µL', hint: range('platelets'), help: 'Blood cells that help clotting.' },
  { kind: 'number', name: 'rdw', label: 'RDW', unit: '%', hint: range('rdw'), help: 'Red cell distribution width: how much red blood cells vary in size.' },
  { kind: 'number', name: 'urine_acr', label: 'Urine albumin/creatinine', unit: 'mg/g', hint: range('urine_acr'), help: 'Protein leaking into the urine, an early sign of kidney damage from high blood pressure or diabetes (ACR).' },
]

// Existing diagnosis. Not model inputs: they only switch on the separate screening estimate for adults who do not know they are ill.
const DIAGNOSIS_SCHEMA: readonly FieldSchema[] = [
  { kind: 'radio', name: 'known_diabetes', label: 'Already told they have diabetes', help: 'Yes if a doctor has told them, or they take insulin or diabetes pills. Choose No to also get a screening estimate for undiagnosed diabetes.', options: YES_NO_UNKNOWN },
  { kind: 'radio', name: 'pregnant', label: 'Currently pregnant', help: 'The model is not validated in pregnancy. Answering Yes does not change the estimate; it adds a warning to the result.', options: YES_NO_UNKNOWN },
  { kind: 'radio', name: 'known_hypertension', label: 'Already told they have high blood pressure', help: 'Yes if a doctor has told them, or they take blood pressure medicine. Choose No to also get a screening estimate for undiagnosed high blood pressure.', options: YES_NO_UNKNOWN },
]

type FormValues = Record<string, string>
const ALL_SCHEMA: readonly FieldSchema[] = [...SCHEMA, ...OPTIONAL_SCHEMA, ...EXTENDED_SCHEMA, ...DIAGNOSIS_SCHEMA]
const EMPTY: FormValues = Object.fromEntries(ALL_SCHEMA.map((f) => [f.name, '']))
const int = (s: string | undefined): number | null => (s === undefined || s.trim() === '' ? null : Number.parseInt(s, 10))
const bool3 = (s: string | undefined): boolean | null => (s === 'yes' ? true : s === 'no' ? false : null)

const num = (s: string | undefined): number | null => (s === undefined || s.trim() === '' ? null : Number(s))

function toInput(v: FormValues): PatientInput {
  return {
    age: num(v.age) ?? Number.NaN,
    sex: v.sex === 'male' ? 'male' : 'female',
    bmi: num(v.bmi) ?? Number.NaN,
    sbp: num(v.sbp), dbp: num(v.dbp), fasting_glucose: num(v.fasting_glucose), hba1c: num(v.hba1c),
    total_cholesterol: num(v.total_cholesterol), hdl: num(v.hdl), ldl: num(v.ldl), triglycerides: num(v.triglycerides),
    smoker: bool3(v.smoker),
    race_ethnicity: int(v.race_ethnicity), education: int(v.education), income_ratio: num(v.income_ratio),
    vigorous_activity: bool3(v.vigorous_activity),
    family_history_heart_attack: bool3(v.family_history_heart_attack), family_history_diabetes: bool3(v.family_history_diabetes),
    pulse: num(v.pulse), creatinine: num(v.creatinine), uric_acid: num(v.uric_acid), alt: num(v.alt), ast: num(v.ast),
    ggt: num(v.ggt), albumin: num(v.albumin), bun: num(v.bun), wbc: num(v.wbc), hemoglobin: num(v.hemoglobin),
    platelets: num(v.platelets), rdw: num(v.rdw), urine_acr: num(v.urine_acr),
    known_diabetes: bool3(v.known_diabetes), known_hypertension: bool3(v.known_hypertension), pregnant: bool3(v.pregnant),
  }
}

const DISEASES: readonly Disease[] = ['diabetes', 'hypertension', 'cvd']

// ─── Screen ───
export function AssessScreen() {
  const { mode, canWrite, me, openAssessment } = useApp()
  const { toast } = useFeedback()
  const [values, setValues] = useState<FormValues>({ ...EMPTY, sex: 'female' })
  const [errors, setErrors] = useState<Record<string, string>>({})
  const [loading, setLoading] = useState(false)
  const [stored, setResult] = useState<{ assessment: Assessment; mode: FeatureMode } | undefined>()
  // A result is only shown while it still matches the selected mode; any input edit clears it.
  const result = stored && stored.mode === mode ? stored.assessment : undefined

  const onChange = (name: string, value: string) => {
    setValues((v) => ({ ...v, [name]: value }))
    setErrors((e) => Object.fromEntries(Object.entries(e).filter(([k]) => k !== name)))
    setResult(undefined)
  }

  const submit = async () => {
    const input = toInput(values)
    const found = validateInput(input)
    if (Object.keys(found).length) { setErrors(found); return }
    setLoading(true)
    try {
      const a = await api.createAssessment(input, mode)
      invalidate('assessments:')
      invalidate('audit')
      setResult({ assessment: a, mode })
    } catch (e) {
      if (e instanceof ApiError && Object.keys(e.fieldErrors).length) setErrors(e.fieldErrors)
      else toast(e instanceof Error ? e.message : 'Could not create the assessment', 'error')
    } finally {
      setLoading(false)
    }
  }

  const reset = () => { setValues({ ...EMPTY, sex: 'female' }); setErrors({}); setResult(undefined) }

  return (
    <div className="flex h-full min-h-0 flex-col gap-6 overflow-y-auto p-6">
      <PageHeader title="New assessment" subtitle="Enter routine checkup values to estimate diabetes, hypertension and CVD risk together." />
      {!canWrite && <div className="overflow-hidden rounded-[var(--radius-lg)] border border-[var(--color-border)]"><RoleNotice>Signed in as {me.email} with a read-only role. You can review existing assessments but not create new ones.</RoleNotice></div>}
      <div className="flex shrink-0 flex-col">
        <SplitPane
          natural
          left={
            <form className="flex flex-col" onSubmit={(e) => { e.preventDefault(); void submit() }} noValidate aria-label="Patient values">
              <div className="border-b border-[var(--color-border)] px-6 py-4">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-display text-[16px] font-bold text-[var(--color-text-primary)]">
                    Patient values
                  </h2>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)]">
                    Standard Clinical Panel
                  </span>
                </div>
                <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">Optional labs may be left blank. In strict mode, glucose and blood pressure are not used to predict their own condition.</p>
              </div>
              <div className="grid grid-cols-1 gap-4 px-6 py-5 sm:grid-cols-2">
                {SCHEMA.map((f) => <Field key={f.name} schema={f} value={values[f.name] ?? ''} error={errors[f.name]} disabled={!canWrite || loading} onChange={onChange} />)}
              </div>
              <div className="border-t border-[var(--color-border)] bg-[var(--color-surface-2)]/40 px-6 py-3.5">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-display text-[13px] font-bold text-[var(--color-text-primary)]">
                    Optional: socioeconomic and lifestyle
                  </h2>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)]">
                    Secondary Covariates
                  </span>
                </div>
                <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">Not part of a routine checkup, but measurably improve the model&apos;s accuracy when available. Leave blank if unknown.</p>
              </div>
              <div className="grid grid-cols-1 gap-4 px-6 pb-5 sm:grid-cols-2">
                {OPTIONAL_SCHEMA.map((f) => <Field key={f.name} schema={f} value={values[f.name] ?? ''} error={errors[f.name]} disabled={!canWrite || loading} onChange={onChange} />)}
              </div>
              <div className="border-t border-[var(--color-border)] bg-[var(--color-surface-2)]/40 px-6 py-3.5">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-display text-[13px] font-bold text-[var(--color-text-primary)]">
                    Optional: family history and routine lab panel
                  </h2>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)]">
                    Extended inputs
                  </span>
                </div>
                <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">Usually already in the chart. Each value you add makes the estimate more accurate; leave blank any you do not have. Kidney and liver markers partly reflect disease that is already present.</p>
              </div>
              <div className="grid grid-cols-1 gap-4 px-6 pb-5 sm:grid-cols-2">
                {EXTENDED_SCHEMA.map((f) => <Field key={f.name} schema={f} value={values[f.name] ?? ''} error={errors[f.name]} disabled={!canWrite || loading} onChange={onChange} />)}
              </div>
              <div className="border-t border-[var(--color-border)] bg-[var(--color-surface-2)]/40 px-6 py-3.5">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-display text-[13px] font-bold text-[var(--color-text-primary)]">
                    Optional: existing diagnosis and pregnancy
                  </h2>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)]">
                    Screening estimate
                  </span>
                </div>
                <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">Does not change the estimate above. If you say the adult has no known diagnosis, a second, separate estimate is shown for that disease. The model is not validated in pregnancy.</p>
              </div>
              <div className="grid grid-cols-1 gap-4 px-6 pb-5 sm:grid-cols-2">
                {DIAGNOSIS_SCHEMA.map((f) => <Field key={f.name} schema={f} value={values[f.name] ?? ''} error={errors[f.name]} disabled={!canWrite || loading} onChange={onChange} />)}
              </div>
              <div className="flex items-center justify-end gap-2 border-t border-[var(--color-border)] px-6 py-3">
                <Button type="button" onClick={reset} disabled={loading}>Clear</Button>
                <Button type="submit" variant="primary" loading={loading} disabled={!canWrite}>Estimate risk</Button>
              </div>
            </form>
          }
          right={
            <div className="flex min-h-[420px] flex-1 flex-col">
              <div className="border-b border-[var(--color-border)] px-6 py-4">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="font-display text-[16px] font-bold text-[var(--color-text-primary)]">
                    Estimated risk
                  </h2>
                  <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface-2)] px-2.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--color-text-secondary)]">
                    Cascade Multitask
                  </span>
                </div>
                <p className="mt-1 text-[12px] text-[var(--color-text-secondary)]">Joint estimate for the three conditions. Mode: {(result ? stored?.mode : mode) === 'strict' ? 'Strict (leakage-free)' : 'Full features'}.</p>
              </div>
              {loading ? <SkeletonRows rows={5} /> : !result ? (
                <div className="flex flex-1 flex-col items-center justify-center p-6">
                  <EmptyState title="No estimate yet" hint="Fill in the patient values and select Estimate risk." />
                  <div className="mt-6 w-full max-w-sm rounded-xl border border-[var(--color-border)] bg-[var(--color-surface-2)]/60 p-4 text-[12px]">
                    <div className="eyebrow mb-2">Evaluated Clinical Endpoints</div>
                    <ul className="space-y-2 text-[var(--color-text-secondary)]">
                      <li className="flex items-center justify-between">
                        <span className="font-medium text-[var(--color-text-primary)]">Type 2 Diabetes</span>
                        <span className="font-mono-fig text-[11px]">ICD-10 E11</span>
                      </li>
                      <li className="flex items-center justify-between">
                        <span className="font-medium text-[var(--color-text-primary)]">Essential Hypertension</span>
                        <span className="font-mono-fig text-[11px]">ICD-10 I10</span>
                      </li>
                      <li className="flex items-center justify-between">
                        <span className="font-medium text-[var(--color-text-primary)]">Cardiovascular Disease (CVD)</span>
                        <span className="font-mono-fig text-[11px]">ICD-10 I20–I25</span>
                      </li>
                    </ul>
                  </div>
                </div>
              ) : (
                <div className="anim-fade px-6 py-4 flex flex-col gap-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)] px-4 py-2.5 text-[12px]">
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-[var(--color-text-primary)]">Patient:</span>
                      <span className="text-[var(--color-text-secondary)]">
                        {result.input.age}y, {result.input.sex === 'male' ? 'Male' : 'Female'} · BMI {result.input.bmi} kg/m²
                      </span>
                    </div>
                    <span className="rounded-full border border-[var(--color-border)] bg-[var(--color-surface)] px-2.5 py-0.5 font-mono-fig text-[11px] font-semibold text-[var(--color-text-secondary)]">
                      XGBoost v{result.model_version}
                    </span>
                  </div>
                  <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
                    <div className="eyebrow mb-2">10-Year Predicted Risk Estimates</div>
                    <div className="divide-y divide-[var(--color-border)]">
                      {DISEASES.map((d) => <RiskRow key={d} disease={d} risk={result.risks[d]} />)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--color-border)] bg-[var(--color-surface)] p-4 shadow-xs">
                    <div className="flex items-center justify-between mb-3">
                      <div className="eyebrow">Strongest driver per condition</div>
                      <span className="text-[11px] text-[var(--color-text-secondary)] font-mono-fig">TreeSHAP</span>
                    </div>
                    <ul className="flex flex-col gap-2 text-[12px]">
                      {DISEASES.map((d) => {
                        const top = result.explanation[d].positive[0]
                        return (
                          <li key={d} className="flex items-center justify-between gap-3 rounded-lg border border-[var(--color-border)] bg-[var(--color-surface-2)] px-3.5 py-2.5">
                            <span className="font-medium text-[var(--color-text-primary)]">{DISEASE_LABEL[d]}</span>
                            <div className="flex items-center gap-2">
                              <span className="font-mono-fig font-bold text-[var(--color-text-primary)]">{top ? `${top.feature} (${top.value})` : 'None'}</span>
                              {top && (
                                <span className="rounded bg-[var(--color-brand-light)] px-1.5 py-0.5 text-[10px] font-bold text-[var(--color-brand-dark)] font-mono-fig">
                                  +{Math.abs(top.contribution).toFixed(1)} pts
                                </span>
                              )}
                            </div>
                          </li>
                        )
                      })}
                    </ul>
                  </div>
                  <div className="flex justify-end pt-2 pb-2">
                    <Button variant="primary" onClick={() => openAssessment(result.id)}>Open full assessment</Button>
                  </div>
                </div>
              )}
            </div>
          }
        />
      </div>
    </div>
  )
}
