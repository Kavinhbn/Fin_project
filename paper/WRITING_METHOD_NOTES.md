# Notes for writing the paper

Kept for the author. Plain words on purpose. Nothing here goes into the paper itself.

## 1. Where this comes from

A friend's shared Claude chat (a different project, an API-security tool, 281 messages) was read on 2026-12-22. **Only part of it was read in full**: the outline of messages 122 to 281 and about 15 key messages. Messages 8 to 115 were not read, and the first messages and his files are hidden in the share link. What follows is what that chat shows, plus what we already do. It is not a copy of his paper or his prompts.

His own words in that chat: his paper showed "3 percent plagiarism" and an asterisk for AI on Turnitin. That is his statement; the chat has no screenshot. Turnitin shows an asterisk when its AI score is under 20%, so it is not proof that the text is "not AI".

The department's own sample paper and slides are kept **locally only** in `paper/department_reference/` (gitignored; see the README there for the rules and where our paper differs).

## 2. The method that worked in that chat (steps to follow)

1. **Audit first, write second.** Build a table of what the project really does, what the results files really say, and where they disagree. Fix the disagreements before any sentence is written.
2. **Run the statistics the way the protocol says, then report whatever comes out.** Protocol first, same settings for every group, a check on every run, results reported even when they are not impressive.
3. **Every number comes from a file.** In his chat: 126 numbers checked, all found in his files or the cited papers. Ours: `verify_claims()` in `scripts/build_paper_docx.py` (161 checks) and the number macros in `paper/tables/numbers.tex`.
4. **Every reference is real and says what we say it says.** Checked against Crossref or arXiv, and against the full text where we have it. Ours: `scripts/build_paper_references.py` (it refuses a record whose author, year or title does not match).
5. **Follow the department layout**: section order, paragraph counts, keyword counts, caption length. Ours: `scripts/build_paper_docx.py` prints the keyword counts.
6. **Simple wording**: short sentences, common words, no heavy terms when a plain one exists.
7. **Keep a notes file of open items and questions**, and ask the guide the real questions instead of guessing.
8. **Run the college Turnitin check on the final Word file, then read the whole paper aloud and change any sentence into your own way of saying it.**
9. **Say honestly how it was written**: "The results and facts come from our project and the cited papers; the writing was done with AI assistance and then checked line by line." Check whether your guide's rules allow AI help at all before you submit.

## 3. What we do NOT do

- **No humanizer, and no rewriting to beat a detector.** The friend's Claude refused it, and so do we. A low score does not change what a human reader sees.
- **No copying of other papers' sentences, and no "rephrasing" them.** Rephrasing another paper's sentences keeps its structure and is still plagiarism. Writing new sentences from our own facts is different.
- **No claim that is not in a file.** No invented numbers, no invented references, no "we are the first to...".
- **No change to the model, inputs, labels or calibration based on cycles already used for testing** (J 2017-18 for comparison only, L 2021-23, A-C 1999-2004, Korea).
- **Korean (KNHANES) raw data are never uploaded or shared.** Only totals go in `reports/`.

## 4. Where each table comes from

| Table | Shows | Report file in `reports/` | Script that made it | Protocol |
|---|---|---|---|---|
| 1 | Test AUROC, all models | `metrics.json` | `python -m models.train` | |
| 2 | Paired comparison | `paired_comparison.json` | `evaluate_paired_comparison.py` | |
| 3 | Effect of added inputs | `input_ablation.json` | `evaluate_input_ablation.py` | |
| 4 | Subgroups | `model_card_strict.json` | `python -m models.package` | |
| 5 | Conformal sets | `conformal_strict.json` | `python -m models.package` | |
| 6 | Re-weighted conformal, earlier cycles | `conformal_shift.json` | `evaluate_conformal_shift.py` | |
| 7 | Explanation stability | `explanation_stability*.json` | `evaluate_explanation_stability.py` | |
| 8, 9 | Note verifier | `verifier_catch*.json` | `evaluate_verifier_catch.py` | |
| 10 | Note writers | `note_writer_eval*.json` | `evaluate_note_writer.py` (needs an LLM key; the owner runs it) | |
| 11 | Later cycle 2021-23, scored once | `untouched_cycle_L_*.json` | `evaluate_untouched_cycle.py` | `PROTOCOL_UNTOUCHED_CYCLE_2021_23.md` |
| 12, 13 | Undiagnosed adults; coverage by age | `screening_reliability_*.json` | `analyze_screening_reliability.py` | |
| 14 | Link to later deaths | `mortality_validation_*.json` | `analyze_mortality_validation.py` | |
| 15 | Search for more inputs | `new_inputs_*.json` | `analyze_new_inputs.py` | |
| 16 | Earlier era 1999-2004 | `earlier_cycles_ABC_*.json` | `evaluate_earlier_cycles.py` | `PROTOCOL_EARLIER_CYCLES_1999_2004.md` |
| 17, 18 | Decision curves; undiagnosed-case ranking | `net_benefit_*.json` | `analyze_net_benefit.py` | |
| 19 | Korea (reduced model) | `knhanes_K_*.json` | `evaluate_knhanes.py` (local only) | `PROTOCOL_KNHANES_2019_2024.md` |
| 20, 21 | Neural models and clinical risk scores | `baselines_positioning_20261221_162940.json` | `colab_baselines_and_positioning.py` (Colab) | `PROTOCOL_NEURAL_AND_CLINICAL_BASELINES.md` |

Tables and number macros are rebuilt by `scripts/make_paper_assets.py`; the Word file by `scripts/build_paper_docx.py`. A file whose name ends in `_quick` or that has a model marked NOT RUN is refused for Tables 20 and 21.

## 5. If the guide asks "how did you get this number?"

Say it as a chain:

1. The public CDC files were downloaded by `scripts/download_nhanes.py`.
2. The model was trained on cycles 2005-2016 and tested on 2017-18 (`models.train`).
3. Each later check was written down in a protocol file and committed **before** it was scored.
4. The script wrote a report file under `reports/`.
5. `make_paper_assets.py` turned the report into the table or the number in the text. No number is typed by hand.
6. `build_paper_docx.py` stops if a sentence says something the report does not support.

If he asks to see it: open the report file, show the protocol with its commit date (`git log paper/PROTOCOL_*.md`), and run `py scripts/build_paper_docx.py` to show the checks passing.

## 6. Honest points to keep in the text (do not soften)

- The cascade is **not** more accurate than independent XGBoost (macro AUROC 0.856 vs 0.856). Its value is the explanation split, checked notes and abstention.
- It **is** more accurate than logistic regression (+0.020) and the random forest (+0.010) on the 2017-18 cycle.
- No neural model beat the cascade or independent XGBoost; the neural models were not tuned and XGBoost was (Table 20).
- The two risk scores forecast 10-year events and the label is current disease, so Table 21 is a ranking comparison only. Framingham coefficients came from a calculator listing, not checked against a worked example.
- The task is detecting current disease from one survey, not forecasting. Several lab inputs partly reflect disease already present.
- The verifier cannot judge meaning ("This is clearly diabetes" gets through). Do not cite "0 flagged claims" as proof it works.
- The model is a research prototype, not a clinical tool.

## 7. Open items for the author

- [ ] Korean agency (KDCA) terms: read the pledge shown when you downloaded the files, check the purpose you registered, and register the paper with KDCA after publication. Table 19 can be dropped without touching the model.
- [ ] Ask the guide whether AI-assisted writing is allowed, and add the one-line disclosure he wants.
- [ ] Run the college Turnitin check on the final Word file; keep the report.
- [ ] Read the whole paper aloud and put sentences in your own words where they feel stiff.
- [ ] Decide whether to shorten the abstract (431 words now). Check the word limit in your own department's sample paper and guide.
- [ ] Check the Word layout of Tables 16 to 21 (wide tables).
- [ ] Fill the 3 red `!![N]!!` markers in Related Works (counts of papers per database).
- [ ] Optional: change "predict" to "detect" in the title, since the task is current disease.
