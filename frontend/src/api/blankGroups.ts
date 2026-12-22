import type { PatientInput } from './types'

/**
 * Groups of inputs a clinic may leave blank together. Mirrors models/conformal_masked.py (GROUPS) with the API field names,
 * and BLANK_INPUTS_NOTICE in common/config.py. Used by the mock API only: in live mode the server decides.
 */
const GROUPS: Record<string, (keyof PatientInput)[]> = {
  urine: ['urine_acr'],
  'blood count': ['wbc', 'hemoglobin', 'platelets', 'rdw'],
  'blood chemistry': ['creatinine', 'uric_acid', 'alt', 'ast', 'ggt', 'albumin', 'bun'],
  'family history and pulse': ['family_history_heart_attack', 'family_history_diabetes', 'pulse'],
  'glucose and HbA1c': ['fasting_glucose', 'hba1c'],
  lipids: ['total_cholesterol', 'hdl', 'ldl', 'triglycerides'],
  'blood pressure': ['sbp', 'dbp'],
  'smoking, ethnicity, education, income, activity': ['smoker', 'race_ethnicity', 'education', 'income_ratio', 'vigorous_activity'],
}

export const BLANK_INPUTS_NOTICE =
  'Some inputs were left blank (see the list). The model still answers, but its “uncertain” flag and its 90% reliability figure were checked on complete records only; with inputs blank, tests found the reliability can drop below 90% and the flag may not react. Treat the flag with extra caution.'

/** A group counts as blank only when ALL of its inputs are missing. */
export function blankInputGroups(input: PatientInput): string[] {
  return Object.entries(GROUPS)
    .filter(([, fields]) => fields.every((f) => input[f] === null || input[f] === undefined))
    .map(([name]) => name)
}
