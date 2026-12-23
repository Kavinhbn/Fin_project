// ─── Help content: plain-language explanations of every field, badge and metric in the app ───
// Kept as data (not JSX) so it's easy to scan, review and keep accurate as the app changes.

export interface Term {
  name: string
  plain: string
  why?: string
  technical?: string
}

export const FIELD_GLOSSARY: readonly Term[] = [
  { name: 'Age', plain: 'How many years old the patient is.', why: 'Risk of all three conditions rises with age, on its own and combined with other factors.' },
  { name: 'Sex', plain: 'Male or female, as recorded on the checkup.', why: 'Average risk levels and typical warning signs differ somewhat by sex.' },
  { name: 'BMI', plain: 'Body Mass Index — a simple number from weight and height that estimates body fat.', why: 'A higher BMI is linked to higher risk of all three conditions.', technical: 'kg of weight divided by height in metres, squared' },
  { name: 'Systolic BP', plain: 'The top (higher) number in a blood pressure reading — the pressure when the heart beats.', why: 'Directly used to judge hypertension risk in "Full features" mode; a core measurement.', technical: 'mmHg, e.g. the "120" in "120/80"' },
  { name: 'Diastolic BP', plain: 'The bottom (lower) number in a blood pressure reading — the pressure when the heart rests between beats.', why: 'Same role as systolic BP: a core hypertension measurement.', technical: 'mmHg, e.g. the "80" in "120/80"' },
  { name: 'Fasting glucose', plain: 'Blood sugar level measured after not eating for several hours (usually overnight).', why: 'One of the two standard lab tests used to diagnose diabetes.', technical: 'mg/dL' },
  { name: 'HbA1c', plain: 'A blood test that shows the average blood sugar level over the past 2–3 months, not just right now.', why: 'The other standard diabetes test — more stable than a single glucose reading.', technical: '"glycated haemoglobin", measured as a %' },
  { name: 'Total cholesterol', plain: 'The overall amount of cholesterol (a fat-like substance) in the blood.', why: 'High cholesterol is a well-known contributor to heart disease.', technical: 'mg/dL' },
  { name: 'HDL', plain: 'The "good" cholesterol — it actually helps clear other cholesterol out of the blood.', why: 'Low HDL raises heart disease risk even if total cholesterol looks normal.', technical: 'High-Density Lipoprotein, mg/dL' },
  { name: 'LDL', plain: 'The "bad" cholesterol — it\'s the kind that builds up in artery walls.', why: 'High LDL is one of the strongest lab predictors of heart disease.', technical: 'Low-Density Lipoprotein, mg/dL' },
  { name: 'Triglycerides', plain: 'Another type of fat carried in the blood, separate from cholesterol.', why: 'High levels are linked to both diabetes and heart disease risk.', technical: 'mg/dL' },
  { name: 'Smoking', plain: 'Whether the patient currently smokes, used to smoke regularly, or has never smoked.', why: 'One of the single biggest controllable risk factors for heart disease.' },
  { name: 'Race / ethnicity', plain: 'A demographic category from the checkup record.', why: 'Some conditions have different average rates across groups in the population data the model was trained on; including it measurably improves the model\'s accuracy.' },
  { name: 'Education', plain: 'Highest level of school completed.', why: 'Correlates with lifestyle and healthcare-access patterns that affect risk; adding it improved the model\'s accuracy in testing.' },
  { name: 'Income-to-poverty ratio', plain: 'A number showing how a household\'s income compares to the official poverty line for its size — 1.0 means exactly at the line, higher means wealthier.', why: 'Financial stress is linked to worse health outcomes; this is capped at 5 in the data (anything 5x the poverty line or above is just recorded as 5).' },
  { name: 'Regular vigorous activity', plain: 'Whether the patient regularly does hard exercise — the kind that gets you breathing heavily (running, heavy lifting, fast cycling).' },
  { name: 'Currently pregnant', plain: 'Whether the patient is pregnant now. It does not change the estimate; answering Yes adds a warning, because the model was not checked in pregnancy.', why: 'Pregnancy changes blood pressure and blood tests. Our 2017-18 test data had only 55 pregnant women, too few to check the model for them. Leaving pregnant women out of training made no difference to everyone else.' },
  { name: 'Already told they have diabetes / high blood pressure', plain: 'Whether a doctor has already told the patient they have the disease, or they take medicine for it. It is not used to make the main estimate. If you answer No, a separate screening estimate is shown for that disease.', why: 'The main estimate mixes people who already know they are ill with people who do not. A model trained only on adults without a known diagnosis ranked those adults better in testing (AUROC about +0.02 to +0.03, repeated on 2017-18). It has no uncertain flag and was only tested on survey data.' },
  { name: 'Close relative had a heart attack / has diabetes', plain: 'Whether a parent, brother or sister has had a heart attack, or has diabetes.', why: 'Family history is one of the strongest signals that is cheap to collect: in testing it raised accuracy more than any lifestyle question.' },
  { name: 'Pulse rate', plain: 'The resting heart rate, in beats per minute, usually taken together with the blood pressure.', why: 'A higher resting pulse goes with higher blood pressure and heart risk.', technical: 'beats per minute' },
  { name: 'Creatinine, uric acid, BUN, serum albumin', plain: 'Routine blood-chemistry values, mostly waste products the kidneys clear from the blood and the main blood protein.', why: 'They show how well the kidneys are working. Kidney strain is both a result and a warning sign of high blood pressure and diabetes, so these values help the model recognise disease that is already present.', technical: 'mg/dL (albumin in g/dL)' },
  { name: 'ALT, AST, GGT', plain: 'Liver enzymes from a routine blood panel.', why: 'Raised values often go with fat in the liver, which is closely linked to diabetes and to metabolic problems.', technical: 'U/L' },
  { name: 'White blood cells, haemoglobin, platelets, RDW', plain: 'The standard "complete blood count": infection-fighting cells, oxygen-carrying protein, clotting cells, and how much red blood cells vary in size.', why: 'Small shifts in these go with long-term inflammation, which is common in diabetes, high blood pressure and heart disease.' },
  { name: 'Urine albumin/creatinine', plain: 'A urine test that measures a small amount of protein (albumin) leaking from the kidneys, compared with the urine concentration.', why: 'One of the earliest signs of kidney damage caused by high blood pressure or diabetes, so it is a strong clue for both.', technical: 'mg/g (ACR)' },
]

export const BADGE_GLOSSARY: readonly Term[] = [
  { name: 'Low / Moderate / High', plain: 'The model\'s best-guess risk level for this patient, based on the estimated probability.' },
  { name: 'Uncertain', plain: 'The model is telling you it genuinely isn\'t confident either way for this patient, and would rather say "I don\'t know" than guess.', why: 'This uses a method called conformal prediction: instead of always giving one answer, the model checks whether both "has it" and "doesn\'t have it" are still plausible given how well it performed on similar cases before. If both are plausible, it flags Uncertain rather than picking one. A patient can be both "High" (the raw probability leans that way) and "Uncertain" (the model can\'t rule out the opposite) at the same time — that\'s not a contradiction, it\'s the model being honest about the limits of its own confidence.' },
  { name: 'Interval', plain: 'A range around the percentage showing how much that number could reasonably wobble, based on how the model performed on data it wasn\'t trained on.' },
  { name: 'AI-generated', plain: 'An AI language model wrote this note; its name is shown next to the badge.', why: 'The AI only drafts the wording. Every statement it makes is then checked by the app (see Verified) before it is shown, so a wrong claim is dropped instead of displayed.' },
  { name: 'Template-written', plain: 'This note was put together from fixed sentence patterns filled in with this patient\'s numbers. No AI model was involved.', why: 'This is what you get when no AI writer is set up. It is checked in exactly the same way as an AI-written note.' },
  { name: 'LLM unavailable · template used', plain: 'An AI writer is set up, but it did not answer in time or sent back something unusable, so the app used the fixed template instead.', why: 'The note is still complete and still checked. The badge exists so a quiet switch away from the AI is visible to you rather than hidden.' },
  { name: 'Mock note (demo data)', plain: 'A made-up example note shown in the demo mode of the app. It was not produced from a real patient, a real model or a real writer.' },
  { name: 'Verified', plain: 'Every statement about this patient\'s risk percentages and main risk drivers was checked against the model\'s actual output before being shown, and cross-disease claims were also checked against a small medical reference.', why: 'The general lifestyle advice is only screened for things the app must never say, such as drug doses, treatment orders or a diagnosis. It is not fact-checked, so a clinician still has to read it. That is what the review step is for.' },
  { name: 'Flagged', plain: 'Something the note-writer tried to say didn\'t match the model\'s numbers, so it was removed and listed separately instead of silently shown as fact.' },
  { name: 'Awaiting review / Reviewed', plain: 'Whether a clinician has signed off on this note yet. The app never treats its own output as final — a person has to review it.' },
]

export const EXPLANATION_GLOSSARY: readonly Term[] = [
  { name: '"Raises risk" / "Lowers risk" bars', plain: 'For each disease, the top few things pushing this specific patient\'s number up, and the top few pulling it down, compared to a typical adult.', why: 'Figures are in "percentage points" — e.g. "+7 pts" means that factor alone accounts for roughly 7 percentage points of this patient\'s estimated risk.' },
  { name: 'Direct / Through diabetes / Through hypertension', plain: 'For cardiovascular disease (CVD) specifically, the app splits the estimate into three parts: risk that comes straight from the patient\'s own numbers (Direct), risk that flows in because the patient is likely diabetic (Through diabetes), and risk that flows in because they\'re likely hypertensive (Through hypertension).', why: 'This is a model-based estimate of how the three conditions interact, not a proven medical fact about causation — it shows what the model is doing, not a guarantee of what\'s biologically happening in this patient.' },
]

export const METRIC_GLOSSARY: readonly Term[] = [
  { name: 'Macro AUROC', plain: 'How well the model can tell apart people who truly have a condition from people who don\'t, averaged across all three diseases.', why: '0.50 = no better than a coin flip. 1.00 = perfect. This model scores around 0.86–0.91 depending on the mode — solidly useful, not perfect.' },
  { name: 'Macro F1', plain: 'A single score balancing two things: when the model says "at risk", how often is it right, and out of everyone truly at risk, how many did it actually catch. Averaged across the three diseases.' },
  { name: 'Calibration error (ECE)', plain: 'Whether "70% risk" really means about 70 out of 100 similar patients turn out to have the condition. A lower number is better — it means the percentages can be trusted at face value.' },
  { name: 'Conformal coverage', plain: 'How often the model\'s "confident" answers (Low/Moderate/High, not Uncertain) actually turn out correct, measured on real patients the model never trained on. This is set up so it should be right about 90% of the time when it is confident.' },
  { name: 'Calibration chart', plain: 'A graph comparing the risk percentage the model predicted against how often that risk actually showed up in real patients. A perfect model would trace the dashed diagonal line exactly.' },
  { name: 'Baseline comparison', plain: 'How this model stacks up against several standard alternatives (plain logistic regression, Random Forest, LightGBM, CatBoost, and others) on the same patients, so you can see it isn\'t cherry-picked to look good against nothing.' },
  { name: 'Subgroup performance', plain: 'The same accuracy numbers, but broken out by group — sex, age band, ethnicity — so it\'s visible if the model works noticeably worse for any particular group of people.' },
]
