# Paper draft (IEEE conference format)

**Status: a first draft that has NOT been compiled.** There is no LaTeX on the machine that wrote it,
so the layout, page count and the Fig. 1 drawing have never been seen. A structural check passes
(`scripts/check_paper.py`: citations, references, files, braces, macros), but build it on Overleaf
first and fix whatever the compiler reports.

## What is in this folder

| Path | What it is |
|---|---|
| `main.tex` | The paper (IEEEtran, conference style). |
| `references.bib` | 24 references. 19 were looked up on Crossref and rejected if author, year or title did not match; 5 were written by hand (see below). |
| `tables/*.tex` | Tables. **Generated** from `reports/*.json`. Do not edit. |
| `tables/numbers.tex` | One macro per number quoted in the text (for example `\AurocStrict`). **Generated.** |
| `figures/*.pdf` | Calibration and stability figures. **Generated.** |
| `figures/*.png` | Same figures as PNG, plus the architecture block diagram, for the Word version. **Generated.** |
| `references.json` | The same 24 references with full author lists (UTF-8), for the Word version. **Generated** by `build_paper_references.py`. |
| `Paper_Sample_Format.docx` | The paper in the department's sample format (see below). **Generated** by `scripts/build_paper_docx.py`. |

Regenerate after any retrain or new evaluation (from the repo root):

```
.venv\Scripts\python scripts\make_paper_assets.py     # tables, macros, figures
.venv\Scripts\python scripts\build_paper_references.py  # needs internet; only DOIs are sent
.venv\Scripts\python scripts\check_paper.py            # structure check
```

Because the numbers are macros, the text cannot disagree with `reports/`. If you type a number into
`main.tex` by hand, you lose that guarantee.

## Word version in the department's sample format

`Paper_Sample_Format.docx` follows `Sample Paper.docx.pdf`: US Letter, 1 in margins, Times New Roman 12 pt,
justified body, bold upper-case headings, PICO-style title, abstract with Aim / Materials and Methods /
Result / Conclusion, keywords, Introduction with "Related works", Materials and Methods, Statistical Analysis,
Result (no citations), Discussion, Conclusion, then tables and figures one per page, then Chicago author-date
references, with an "N of M" page footer. The colour highlights and "PARA:1" labels in the sample are the
supervisor's annotations and are not copied. Rebuild it after any retrain with

```
.venv\Scripts\python scripts\make_paper_assets.py
.venv\Scripts\python scripts\build_paper_references.py   # only if the references changed
pip install python-docx                                    # once; not in requirements-dev.txt
.venv\Scripts\python scripts\build_paper_docx.py
```

The numbers come from `reports/` (`metrics.json`, `input_ablation.json`, `input_selection_cv.json`,
`paired_comparison.json`, `conformal_shift.json`, `explanation_stability_ext.json`,
`explanation_stability_disjoint_ext.json`, `verifier_catch*.json`). Before writing the file, the script also
**checks that each qualitative sentence is still true** (for example "the cascade is more accurate than logistic
regression, paired interval excludes zero", "plain calibration under-covers on the test cycle", "age is the top
driver in every window") and stops with a list of the sentences the reports no longer support. After a retrain,
fix those sentences first; never silence the check.

The script prints how often each keyword occurs (the sample asks for at least 8) and how many red
"author must fill in" markers remain. Those are the three `[N]` counts in Related works (papers found in
IEEE Xplore, Google Scholar and academia.edu over the last five years: run the searches yourself and type
the numbers). The sample has no author block, acknowledgement or AI-disclosure section, so none is included;
add your institution's or the venue's AI-use declaration if one is required. The Word file was opened and
exported to PDF with Microsoft Word to check the layout (29 pages, 10 tables, 3 figures); other Word versions may paginate slightly
differently.

## How to compile (easiest way: Overleaf)

1. Make a free account at overleaf.com, choose New Project, Upload Project, and upload a zip of this
   `paper/` folder (it must contain `main.tex`, `references.bib`, `tables/`, `figures/`).
2. Menu, Compiler: pdfLaTeX. Main document: `main.tex`. Press Recompile.
3. IEEEtran and the other packages are already installed there. Without Overleaf, use TeX Live or MiKTeX:
   `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`.
4. If you see "Command ... already defined" it is a name clash with a macro in `tables/numbers.tex`;
   rename that macro in `scripts/make_paper_assets.py` and in `main.tex`.

## What you must do before submitting (nobody can do this for you)

- [ ] Search `main.tex` for **TODO** (they print in red). There are 7: authors, affiliation, contact e-mail
      (4 markers), the repository URL, the AI-assistance disclosure, and one sentence about an unrun ablation.
- [ ] **AI disclosure.** IEEE asks authors to disclose AI-generated content (text, figures, code) in the
      Acknowledgment. This draft and the code were produced with an AI assistant, so say so truthfully.
      A suggested sentence is in the TODO. Check the current rules of your venue.
- [ ] **Pick the venue first, then fit the paper to it.** Page limit, template and deadline differ per
      venue, and I do not know current deadlines, so check each call for papers yourself. Examples of
      IEEE venues in this area: IEEE EMBC, IEEE ICHI, IEEE CBMS, IEEE BIBM (conferences) and IEEE JBHI or
      IEEE Access (journals). These are examples to look up, not recommendations to trust blindly.
- [ ] **Read every sentence and every number against `reports/`.** You are the author and you answer
      for it. Ask your guide to read it before you submit.
- [ ] **Check the 5 hand-written references** in `scripts/build_paper_references.py` (the NeurIPS and JMLR
      papers and the NHANES web page) against the publisher pages.
- [ ] **Similarity check.** Venues run plagiarism software. The text is written fresh, not copied from
      abstracts, but run your institution's checker anyway.
- [ ] **Ethics statement.** NHANES is public and de-identified; many institutions treat this as exempt,
      but confirm with yours and state it if the venue asks.
- [ ] Decide the open questions below.

## How a paper like this is organised (for a first-time author)

Write in this order; it is easier than starting at the top.

1. **Results first.** Look at the tables and figures and decide the 3 to 5 messages.
2. **Methods.** Enough detail that another person could repeat it. Say what you did, not why it is good.
3. **Introduction.** The problem, the gap, your contributions as a list. No results here except one line.
4. **Related work.** Group by idea, not by paper. Say how you differ.
5. **Discussion and limitations.** The honest part. Reviewers trust a paper more when it names its own weak points.
6. **Abstract last.** About 200 words: problem, method, main numbers, main limitation.

Rules that keep you out of trouble:
- Every claim needs a number, a citation or a clear reason. Avoid "novel", "first", "state of the art".
- Say "associated with" or "the model uses", never "causes".
- Do not describe a result as significant unless a test supports it.
- Negative results belong in the paper. This draft reports three: the cascade is not more accurate,
  Boruta+SMOTE did not help, and the verifier misses meaning-level errors.

## What this paper does NOT claim (keep it that way)

- It does not claim the cascade beats independent models (it does not).
- It does not claim causal mediation. "Via diabetes" means "through the model's diabetes output".
- It does not claim the verifier makes notes safe. It catches the defect families it has rules for.
- It does not claim explanations are stable in general: "no detectable drift" in one small study.
- It does not claim clinical use, or that the knowledge graph is correct: it is unreviewed.
- It does not claim to predict future disease: NHANES is cross-sectional, so this classifies current status.

## Questions a reviewer is likely to ask

- *Why no external validation?* Only NHANES was used. The draft says so. A hospital dataset would help
  (MIMIC-IV needs credentialing) and is listed as future work.
- *Why is the baseline comparison weak?* Only XGBoost was tuned; there is no paired test. Stated in the paper.
  Tuning all baselines the same way is a cheap fix if you have time.
- *Where is LIME?* The code and the paper use SHAP only. If your synopsis or guide promised "SHAP and LIME",
  tell me and I can add a small offline SHAP-versus-LIME agreement study; otherwise do not mention LIME.
- *Are the verifier numbers meaningful?* They come from probes we wrote, and the in-scope set is defined by
  our own rules. The paper says so in the Methods and in the limitations.

## Open decisions

1. **LIME**: does your project guide's title or synopsis promise it? (see above)
2. **Literature list 2, entry 2** in `LITERATURE_REVIEW.md` mixes two different papers (a 2024 Laplacian
   graph neural network paper and a 2025 generative-framework paper). Decide which one you mean.
   Neither is cited in this paper.
3. **Extended inputs.** The Word paper now reports a controlled ablation (`reports/input_ablation.json`, Table 2)
   instead of the old socioeconomic sentence. `main.tex` and `references.bib` were no longer in this folder on
   2026-12-18 and were never committed, so the IEEE LaTeX version is not maintained; ask for it to be rebuilt
   from the Word text if you still need it.
4. **Push to GitHub.** The two earlier local commits and these files are not pushed. Nothing has been
   committed for the paper yet.

## Length

With 7 tables and 3 figures this will likely run past a 6-page limit. If you must cut, in this order:
merge Tables `verrounds` and `verfam`; turn the writers table and the subgroup table into one sentence each;
shorten Related Work; move the stability Table to a supplement and keep Fig. 3.
