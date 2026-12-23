// ─── Domain types (mirror api/schemas.py in the Python backend) ───

export type Disease = 'diabetes' | 'hypertension' | 'cvd'
export type Level = 'low' | 'moderate' | 'high' | 'uncertain' | 'not_assessed'
export type Role = 'clinician' | 'viewer' | 'admin'
export type FeatureMode = 'strict' | 'full'
export type Sex = 'male' | 'female'

export interface Me {
  email: string
  name: string
  role: Role
}

export interface PatientInput {
  age: number
  sex: Sex
  bmi: number
  sbp: number | null
  dbp: number | null
  fasting_glucose: number | null
  hba1c: number | null
  total_cholesterol: number | null
  hdl: number | null
  ldl: number | null
  triglycerides: number | null
  smoker: boolean | null
  // Optional socioeconomic/lifestyle fields: improve accuracy when provided, never required.
  race_ethnicity: number | null
  education: number | null
  income_ratio: number | null
  vigorous_activity: boolean | null
  // Extended optional inputs (family history + routine lab panel): improve accuracy when provided.
  family_history_heart_attack: boolean | null
  family_history_diabetes: boolean | null
  pulse: number | null
  creatinine: number | null
  uric_acid: number | null
  alt: number | null
  ast: number | null
  ggt: number | null
  albumin: number | null
  bun: number | null
  wbc: number | null
  hemoglobin: number | null
  platelets: number | null
  rdw: number | null
  urine_acr: number | null
  /** Existing diagnosis, used only for the screening estimate (not a model input). false = no known diagnosis. */
  known_diabetes?: boolean | null
  known_hypertension?: boolean | null
  /** Not a model input: true only adds the 'not validated in pregnancy' notice. */
  pregnant?: boolean | null
}

export const RACE_ETHNICITY_OPTIONS: readonly { value: number; label: string }[] = [
  { value: 1, label: 'Mexican American' },
  { value: 2, label: 'Other Hispanic' },
  { value: 3, label: 'Non-Hispanic White' },
  { value: 4, label: 'Non-Hispanic Black' },
  { value: 5, label: 'Other / multiracial' },
]

export const EDUCATION_OPTIONS: readonly { value: number; label: string }[] = [
  { value: 1, label: 'Less than 9th grade' },
  { value: 2, label: '9th-11th grade' },
  { value: 3, label: 'High school graduate / GED' },
  { value: 4, label: 'Some college or AA degree' },
  { value: 5, label: 'College graduate or above' },
]

export interface DiseaseRisk {
  probability: number
  ci: [number, number] | null
  level: Level
  uncertain?: boolean
}

export interface Driver {
  feature: string
  value: string
  contribution: number
}

export interface DiseaseExplanation {
  positive: Driver[]
  negative: Driver[]
}

export interface CvdPathways {
  direct: number
  via_diabetes: number
  via_hypertension: number
}

export interface NoteSection {
  title: string
  body: string
}

export interface FlaggedClaim {
  claim: string
  reason: string
}

export interface Note {
  sections: NoteSection[]
  generated_at: string
  verifier: { checked: number; passed: number; flagged: FlaggedClaim[] }
  reviewed_by: string | null
  /** 'template' | 'groq:<model>' | 'nvidia:<model>' | 'template-fallback' | 'mock' */
  writer: string
}

export interface Assessment {
  id: string
  version: number
  created_at: string
  created_by: string
  mode: FeatureMode
  input: PatientInput
  risks: Record<Disease, DiseaseRisk>
  explanation: Record<Disease, DiseaseExplanation>
  cvd_pathways: CvdPathways
  model_version: string
  disclaimer: string
  note: Note | null
  /** Input groups the clinic left blank; the 90% reliability figure was only checked on complete records. */
  blank_input_groups?: string[]
  completeness_note?: string | null
  /** Chance that measurement would find a so-far undiagnosed disease (screening model); only for diseases the adult does not know they have. */
  screening?: Partial<Record<'diabetes' | 'hypertension', number>>
  screening_note?: string | null
  pregnancy_note?: string | null
}

export interface Metric {
  label: string
  value: number
  ci: [number, number]
}

export interface SubgroupRow {
  group: string
  n: number
  auroc: number
  ece: number
}

export interface BaselineRow {
  model: string
  diabetes: number
  hypertension: number
  cvd: number
}

export interface ModelCard {
  model_version: string
  mode: FeatureMode
  metrics: Metric[]
  calibration: { predicted: number; observed: number }[]
  subgroups: SubgroupRow[]
  baselines: BaselineRow[]
}

export interface AuditEntry {
  id: string
  timestamp: string
  user: string
  model_version: string
  input_hash: string
  verifier: 'passed' | 'flagged' | 'not_run'
}

export class ApiError extends Error {
  readonly status: number
  readonly fieldErrors: Record<string, string>

  constructor(status: number, message: string, fieldErrors: Record<string, string> = {}) {
    super(message)
    this.status = status
    this.fieldErrors = fieldErrors
  }
}

export interface AuthConfig {
  mode: 'dev' | 'iap' | 'password' | 'mock'
}

export interface Api {
  isMock: boolean
  me(): Promise<Me>
  authConfig(): Promise<AuthConfig>
  /** Dev mode only; the backend 404s this outside dev mode. */
  devLogin(name: string, role: Role): Promise<Me>
  /** Password mode only (real login): the backend 404s this outside password mode. */
  login(email: string, password: string): Promise<Me>
  logout(): Promise<void>
  disclaimer(): Promise<string>
  notice(): Promise<string | null>
  createAssessment(input: PatientInput, mode: FeatureMode): Promise<Assessment>
  listAssessments(mode: FeatureMode): Promise<Assessment[]>
  getAssessment(id: string): Promise<Assessment>
  generateNote(id: string): Promise<Assessment>
  markReviewed(id: string, version: number): Promise<Assessment>
  modelCard(mode: FeatureMode): Promise<ModelCard>
  audit(): Promise<AuditEntry[]>
}
