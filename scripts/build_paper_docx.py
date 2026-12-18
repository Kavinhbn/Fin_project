"""Build the Word version of the paper, laid out like the department's sample paper.

Layout copied from the sample (Sample Paper.docx.pdf): US Letter, 1 in margins, Times New Roman 12 pt,
justified body, bold upper-case section headings, abstract with Aim / Materials and Methods / Result /
Conclusion, "N of M" page footer, tables and figures collected after the Conclusion (one per page),
table captions above ("TABLE 1 ..."), figure captions below ("Fig. 1. ..."), Chicago author-date
citations and reference list.

Nothing numeric is typed here: every number comes from paper/tables/numbers.tex and paper/tables/*.tex
(both generated from reports/*.json by scripts/make_paper_assets.py) and the references come from
paper/references.json (scripts/build_paper_references.py). Run those two first, then:

    pip install python-docx
    .venv\\Scripts\\python scripts\\build_paper_docx.py

Markup used inside the strings below: [[Name]] = number macro, <<key>> / <<k1|k2>> = (author year)
citation, <<@key>> = narrative citation, **bold**, __italic__, _{sub}, ^{sup}, !!red!! = something the
author must fill in. "--" becomes an en dash, "<=" and ">=" become the math signs.
"""
from __future__ import annotations

import io
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, cast

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor, Twips

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
OUT = PAPER / "Paper_Sample_Format.docx"
FONT = "Times New Roman"
TEXT_WIDTH_DXA = 9360  # 6.5 in

TITLE = ("Machine Learning-Based Prediction of Diabetes, Hypertension and Cardiovascular Comorbidities "
         "Using Clinical and Demographic Data: A Classifier-Chain Cascade with Verified Explanations "
         "in Comparison with Independent Gradient-Boosted Models")
KEYWORDS = ["Diabetes", "Hypertension", "Cardiovascular disease", "Classifier chain", "XGBoost", "SHAP",
            "Conformal prediction", "NHANES"]


# ------------------------------------------------------------------ data: numbers, references
def load_macros() -> dict[str, str]:
    text = (PAPER / "tables" / "numbers.tex").read_text(encoding="utf-8")
    return {k: v.replace("\\%", "%").replace("--", "\u2013")
            for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text)}


MACROS = load_macros()
REFS: dict[str, dict[str, Any]] = {r["key"]: r for r in json.loads((PAPER / "references.json").read_text("utf-8"))}
CITED: set[str] = set()
PLACEHOLDERS = [0]  # red "author must fill in" markers written so far


def surname_list(ref: dict[str, Any]) -> str:
    fam = [a["family"] for a in ref["authors"]]
    if len(fam) == 1:
        return fam[0]
    if len(fam) == 2:
        return f"{fam[0]} and {fam[1]}"
    if len(fam) == 3:
        return f"{fam[0]}, {fam[1]}, and {fam[2]}"
    return f"{fam[0]} et al."


def year_of(ref: dict[str, Any]) -> str:
    return str(ref["year"]) if ref["year"] else "n.d."


def cite(keys: str, narrative: bool = False) -> str:
    refs = []
    for k in keys.split("|"):
        if k not in REFS:
            raise KeyError(f"unknown reference {k!r}")
        CITED.add(k)
        refs.append(REFS[k])
    if narrative:
        return f"{surname_list(refs[0])} ({year_of(refs[0])})"
    return "(" + "; ".join(f"{surname_list(r)} {year_of(r)}" for r in refs) + ")"


def typo(text: str) -> str:
    return (text.replace("--", "\u2013").replace("<=", "\u2264").replace(">=", "\u2265").replace("->", "\u2192")
            .replace(" - ", " \u2212 "))  # spaced hyphen is a minus sign (only used in the formulas)


def expand(text: str) -> str:
    """Replace [[macro]] and <<cite>> tokens, then fix typography."""
    text = re.sub(r"\[\[(\w+)\]\]", lambda m: MACROS[m.group(1)], text)
    text = re.sub(r"<<(@?)([\w|]+)>>", lambda m: cite(m.group(2), narrative=bool(m.group(1))), text)
    return typo(text)


# ------------------------------------------------------------------ reference list (Chicago author-date)
SMALL = {"a", "an", "the", "and", "but", "or", "nor", "for", "of", "in", "on", "at", "to", "by", "up", "as",
         "with", "from", "into", "over", "across", "via", "per", "vs"}


def headline(title: str) -> str:
    out, start = [], True
    for tok in title.split(" "):
        parts = []
        for i, p in enumerate(tok.split("-")):
            keep = any(c.isupper() for c in p[1:]) or any(c.isdigit() for c in p)
            if not p or keep:
                parts.append(p)
            elif p.lower() in SMALL and len(tok.split("-")) == 1 and not start:
                parts.append(p.lower())
            else:
                j = next((n for n, c in enumerate(p) if c.isalpha()), 0)
                parts.append(p[:j] + p[j].upper() + p[j + 1:])
        out.append("-".join(parts))
        start = tok.endswith(":")
    return " ".join(out)


def author_list(ref: dict[str, Any]) -> str:
    people = ref["authors"]
    if len(people) == 1 and not people[0]["given"]:
        return people[0]["family"]  # organisation
    shown = people[:7] if len(people) > 10 else people
    names = [f"{shown[0]['family']}, {shown[0]['given']}"] + [f"{p['given']} {p['family']}" for p in shown[1:]]
    if len(people) > 10:
        return ", ".join(names) + ", et al."
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]}, and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def end_dot(s: str) -> str:
    return s if s.endswith((".", "?", "!")) else s + "."


def reference_line(ref: dict[str, Any]) -> str:
    year = year_of(ref)
    head = f"{end_dot(author_list(ref))} {end_dot(year)} "
    title = ref["title"] if ref["kind"] == "web" else headline(ref["title"])
    doi = f" https://doi.org/{ref['doi']}." if ref.get("doi") else ""
    venue = ref.get("venue", "").replace(" - ", " \u2013 ")
    if ref["kind"] == "inproceedings":
        venue = headline(venue)
    pages = ref.get("pages", "").replace("-", "\u2013")
    if ref["kind"] == "article":
        vol = ref.get("volume", "")
        if ref.get("issue"):
            issue = ref["issue"].replace("-", "\u2013")
            vol += f" ({issue})"
        loc = f" {vol}" + (f": {pages}" if pages else "")
        return f"{head}\u201c{end_dot(title)}\u201d __{venue}__{loc}.{doi}"
    if ref["kind"] == "inproceedings":
        return f"{head}\u201c{end_dot(title)}\u201d In __{venue}__" + (f", {pages}" if pages else "") + f".{doi}"
    if ref["kind"] == "book":
        return f"{head}__{end_dot(title)}__ {end_dot(ref.get('publisher', ''))}{doi}"
    return f"{head}\u201c{end_dot(title)}\u201d {end_dot(venue)} {ref['url']}."  # web page


def sort_key(ref: dict[str, Any]) -> tuple[Any, ...]:
    def plain(name: str) -> str:
        return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()

    names = [plain(a["family"]) for a in ref["authors"]]
    return names[0], len(names) > 1, names[1:], year_of(ref)


# ------------------------------------------------------------------ low-level Word helpers
def set_fonts(rpr_owner: Any, name: str = FONT) -> None:
    """Write an explicit rFonts (no theme attributes, which would override the name in Word)."""
    rpr = rpr_owner.get_or_add_rPr()
    old = rpr.find(qn("w:rFonts"))
    if old is not None:
        rpr.remove(old)
    el = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
        el.set(qn(f"w:{attr}"), name)
    rpr.insert(0, el)


def style_font(style: Any, size: float, bold: bool = False, italic: bool = False) -> None:
    set_fonts(style.element)
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)


def para_format(style: Any, *, align: Any, before: float = 0, after: float = 0, line: float = 1.15,
                keep_next: bool = False) -> None:
    pf = style.paragraph_format
    pf.alignment = align
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    pf.keep_with_next = keep_next
    pf.widow_control = True


def setup_document() -> Any:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    sec.footer_distance = Inches(0.5)
    defaults = doc.styles.element.find(qn("w:docDefaults"))
    if defaults is not None:  # remove the template's theme fonts from the document defaults
        for rf in defaults.iter(qn("w:rFonts")):
            for attr in list(rf.attrib):
                del rf.attrib[attr]
            for attr in ("ascii", "hAnsi", "eastAsia", "cs"):
                rf.set(qn(f"w:{attr}"), FONT)
    st = doc.styles
    style_font(st["Normal"], 12)
    para_format(st["Normal"], align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=8)
    style_font(st["Heading 1"], 12, bold=True)
    para_format(st["Heading 1"], align=WD_ALIGN_PARAGRAPH.LEFT, before=14, after=6, keep_next=True)
    style_font(st["Footer"], 12)
    para_format(st["Footer"], align=WD_ALIGN_PARAGRAPH.RIGHT)
    for name, size, align, after in (("Paper Title", 14, WD_ALIGN_PARAGRAPH.CENTER, 18),
                                     ("Caption Text", 12, WD_ALIGN_PARAGRAPH.JUSTIFY, 10),
                                     ("Table Text", 10.5, WD_ALIGN_PARAGRAPH.CENTER, 0),
                                     ("Reference", 12, WD_ALIGN_PARAGRAPH.LEFT, 0)):
        s = st.add_style(name, 1)
        s.base_style = st["Normal"]
        style_font(s, size)
        para_format(s, align=align, after=after, line=1.0 if name == "Table Text" else 1.15)
    st["Reference"].paragraph_format.left_indent = Inches(0.5)
    st["Reference"].paragraph_format.first_line_indent = Inches(-0.5)
    props = doc.core_properties
    props.title, props.author, props.last_modified_by, props.comments = TITLE, "", "", ""
    return doc


TOKEN = re.compile(r"(\*\*.+?\*\*|__.+?__|_\{.+?\}|\^\{.+?\}|!!.+?!!)")


def add_rich(par: Any, text: str, size: float | None = None) -> None:
    """Add text with the small inline markup described in the module docstring."""
    for part in TOKEN.split(expand(text)):
        if not part:
            continue
        if part.startswith("**"):
            run = par.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("__"):
            run = par.add_run(part[2:-2])
            run.italic = True
        elif part.startswith("_{"):
            run = par.add_run(part[2:-1])
            run.font.subscript = True
        elif part.startswith("^{"):
            run = par.add_run(part[2:-1])
            run.font.superscript = True
        elif part.startswith("!!"):
            PLACEHOLDERS[0] += 1
            run = par.add_run(part[2:-2])
            run.bold = True
            run.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
        else:
            run = par.add_run(part)
        if size:
            run.font.size = Pt(size)


def add_field(par: Any, instruction: str) -> None:
    for kind in ("begin", None, "separate", "text", "end"):
        run = par.add_run()
        if kind == "text":
            run.text = "1"
        elif kind is None:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = f" {instruction} "
            run._r.append(el)
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), kind)
            run._r.append(el)


class Builder:
    def __init__(self) -> None:
        self.doc = setup_document()
        self.body_text: list[str] = []  # plain text of every body paragraph (for the keyword count)
        self.in_result = False
        footer = self.doc.sections[0].footer.paragraphs[0]
        add_field(footer, "PAGE")
        footer.add_run(" of ")
        add_field(footer, "NUMPAGES")

    # -- text blocks
    def heading(self, text: str, centered: bool = False) -> None:
        par = self.doc.add_paragraph(style="Heading 1")
        par.add_run(text)
        if centered:
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER

    def p(self, text: str, *, style: str | None = None, align: Any = None, after: float | None = None) -> Any:
        if self.in_result and "<<" in text:
            raise ValueError("the sample format has no citations in the Result section")
        par = self.doc.add_paragraph(style=style)
        add_rich(par, text)
        if align is not None:
            par.alignment = align
        if after is not None:
            par.paragraph_format.space_after = Pt(after)
        self.body_text.append(re.sub(r"[*_!]{2}|_\{|\^\{|\}", "", expand(text)))
        return par

    def equation(self, text: str, number: int) -> None:
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        par.paragraph_format.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
        par.paragraph_format.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
        par.add_run("\t")
        add_rich(par, text)
        par.add_run(f"\t({number})")

    def page_break(self) -> None:
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # -- captions, figures, tables
    def caption(self, label: str, text: str, above: bool) -> None:
        par = self.doc.add_paragraph(style="Caption Text")
        run = par.add_run(label + ("  " if above else " "))
        run.bold = True
        add_rich(par, text)
        par.paragraph_format.keep_with_next = above

    def figure(self, filename: str, width_in: float, number: int, text: str) -> None:
        par = self.doc.add_paragraph()
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.paragraph_format.keep_with_next = True
        par.add_run().add_picture(str(PAPER / "figures" / filename), width=Inches(width_in))
        self.caption(f"Fig. {number}.", text, above=False)

    def table(self, number: int, tex_name: str, caption: str, font_pt: float = 10.5) -> None:
        self.caption(f"TABLE {number}", caption, above=True)
        add_latex_table(self.doc, PAPER / "tables" / tex_name, font_pt)


# ------------------------------------------------------------------ tables from the generated .tex
def clean_cell(text: str) -> str:
    text = re.sub(r"\\textit\{(.*?)\}", r"__\1__", text)
    text = re.sub(r"\$([A-Za-z])\$", r"__\1__", text)
    text = text.replace("\\%", "%").replace("$", "").replace("Hypert.", "Hypertension")
    return typo(text.strip())


def parse_tabular(path: Path) -> tuple[list[list[tuple[str, int]]], int]:
    src = path.read_text(encoding="utf-8")
    body = src.split("\\toprule", 1)[1].split("\\bottomrule", 1)[0]
    rows: list[list[tuple[str, int]]] = []
    header_rows: int | None = None
    for chunk in body.split("\\\\"):
        if "\\midrule" in chunk and header_rows is None:
            header_rows = len(rows)
        chunk = re.sub(r"\\(midrule|cmidrule(\([lr]+\))?(\{[\d\-]+\})?)", "", chunk).strip()
        if not chunk:
            continue
        cells: list[tuple[str, int]] = []
        for raw in chunk.split("&"):
            m = re.fullmatch(r"\\multicolumn\{(\d+)\}\{[lcr]\}\{(.*)\}", raw.strip(), re.DOTALL)
            cells.append((clean_cell(m.group(2)), int(m.group(1))) if m else (clean_cell(raw), 1))
        rows.append(cells)
    return rows, header_rows or 1


def cell_margins(cell: Any) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    mar = OxmlElement("w:tcMar")
    for side in ("top", "bottom"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "50")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tcpr.append(mar)


def add_latex_table(doc: Any, path: Path, font_pt: float) -> None:
    rows, n_header = parse_tabular(path)
    n_cols = max(sum(span for _, span in r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    for child in list(tbl_pr):
        if child.tag != qn("w:tblStyle"):
            tbl_pr.remove(child)
    w = OxmlElement("w:tblW")
    w.set(qn("w:w"), str(TEXT_WIDTH_DXA))
    w.set(qn("w:type"), "dxa")
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        for k, v in (("val", "single"), ("sz", "6"), ("space", "0"), ("color", "000000")):
            el.set(qn(f"w:{k}"), v)
        borders.append(el)
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    margins = OxmlElement("w:tblCellMar")
    for side, val in (("top", "40"), ("left", "70"), ("bottom", "40"), ("right", "70")):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), val)
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    for el in (w, jc, borders, layout, margins):
        tbl_pr.append(el)

    # column widths proportional to the longest text in each column (spanning cells ignored)
    weight = [6.0] * n_cols
    for r in rows:
        pos = 0
        for text, span in r:
            if span == 1:
                longest = max(len(line) for line in re.sub(r"__", "", text).split(" ")) if text else 0
                weight[pos] = max(weight[pos], min(len(text), 44) * 0.55 + longest * 0.45)
            pos += span
    widths = [round(TEXT_WIDTH_DXA * x / sum(weight)) for x in weight]
    widths[-1] += TEXT_WIDTH_DXA - sum(widths)
    for i, col in enumerate(table.columns):
        col.width = Twips(widths[i])

    for ri, r in enumerate(rows):
        row = table.rows[ri]
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri < n_header:
            trpr.append(OxmlElement("w:tblHeader"))
        pos = 0
        for text, span in r:
            cell = row.cells[pos]
            if span > 1:
                cell = cell.merge(row.cells[pos + span - 1])
            cell.width = Twips(sum(widths[pos:pos + span]))
            cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            par = cell.paragraphs[0]
            par.style = doc.styles["Table Text"]
            if pos == 0 and ri >= n_header:
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT
            add_rich(par, text, size=font_pt)
            if ri < n_header:
                for run in par.runs:
                    run.bold = True
            pos += span
    if n_header == 2 and rows[0][0][0] == "" and rows[1][0][0]:  # first header column spans both header rows
        top, bottom = table.cell(0, 0), table.cell(1, 0)
        label = bottom.text
        merged = top.merge(bottom)
        for par in merged.paragraphs[1:]:
            par._p.getparent().remove(par._p)
        merged.paragraphs[0].text = ""
        add_rich(merged.paragraphs[0], f"**{label}**", size=font_pt)
        merged.paragraphs[0].style = doc.styles["Table Text"]
        merged.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


# ------------------------------------------------------------------ the paper
def write_paper(b: Builder) -> None:
    doc = b.doc

    # ---- title page
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.LEFT
    par.add_run("Title Page").bold = True
    par.paragraph_format.space_after = Pt(14)
    par = doc.add_paragraph(style="Paper Title")
    par.add_run(TITLE)
    b.heading("ABSTRACT")
    b.p("**Aim:** The aim of the study is to predict diabetes, hypertension and cardiovascular disease together "
        "from routine clinical and demographic data using a classifier-chain cascade, in comparison with "
        "independent gradient-boosted (XGBoost) models, to test whether more informative routine inputs raise "
        "accuracy, and to produce explanations and risk notes that are checked before they are shown. "
        "**Materials and Methods:** In this research, there are two groups. "
        "Group 1 refers to the cascade, in which diabetes and hypertension models feed the cardiovascular model, "
        "and Group 2 refers to independent XGBoost models, one per disease. Both were trained on [[NTrain]] adults "
        "from the NHANES 2005--2016 cycles and tested on [[NTest]] adults from the unseen 2017--2018 cycle "
        "([[NAdults]] adults in all). The models see [[NInputsAll]] inputs: the [[NInputsCore]] original ones plus "
        "[[NInputsNew]] optional additions that are routine in a checkup (family history, pulse, a blood-chemistry "
        "panel, a blood count and the urine albumin/creatinine ratio). Measurements that define a label were "
        "withheld from that label's model (strict mode) and reported separately when allowed (full mode). Performance is given as AUROC with 95% "
        "bootstrap confidence intervals and compared with a paired bootstrap; conformal prediction sets, calibrated "
        "for the shift between survey cycles, allowed the model to abstain; SHAP attributions "
        "were split into direct and mediated parts; and a verifier checked each claim of a generated risk note. "
        "**Result:** In strict mode the cascade reached a macro AUROC of [[AurocStrict]] (95% CI [[AurocStrictLo]]--"
        "[[AurocStrictHi]]). It was more accurate than logistic regression (paired difference [[PairLR]], 95% CI "
        "[[PairLRLo]] to [[PairLRHi]]) and than the random forest ([[PairRF]], [[PairRFLo]] to [[PairRFHi]]), and "
        "indistinguishable from independent XGBoost ([[PairXGB]], [[PairXGBLo]] to [[PairXGBHi]]). The gain over "
        "the first version of the model comes from the added inputs: with identical independent XGBoost models, "
        "the original inputs gave [[AblBase]] and all inputs [[AblAll]]. Allowing glucose and HbA1c raised diabetes "
        "AUROC from [[DMStrict]] to [[DMFull]]. With calibration re-weighted for the shift between survey cycles, "
        "conformal coverage on the unseen cycle was [[CovDMStrict]], [[CovHTNStrict]] and [[CovCVDStrict]] against a "
        "target of 0.90 (plain calibration: [[ShiftPlainDM]], [[ShiftPlainHTN]] and [[ShiftPlainCVD]]), with "
        "[[UncDMStrict]], [[UncHTNStrict]] and [[UncCVDStrict]] of patients left uncertain. "
        "Explanations of models trained on different time windows showed no detectable drift beyond the noise of "
        "retraining. The verifier flagged all [[VerIn]] defective claims it had rules for, but none of "
        "[[VerOut]] paraphrased-overclaim and wrong-advice probes. **Conclusion:** The cascade is more accurate "
        "than the comparison models, and more informative routine inputs, not the cascade, raised accuracy over the "
        "first version; it predicts the three diseases about as accurately as independent boosted models and adds "
        "direct-versus-mediated explanations, checked notes and abstention. The evidence comes from one cross-sectional US survey without external "
        "validation, so the system is a research prototype and not a clinical tool.")
    par = doc.add_paragraph()
    par.add_run("KEYWORDS: ").bold = True
    par.add_run(", ".join(KEYWORDS) + ".")
    b.page_break()

    # ---- introduction
    b.heading("INTRODUCTION")
    b.p("Diabetes, hypertension and cardiovascular disease (CVD) share risk factors and often occur together. In "
        "the National Health and Nutrition Examination Survey (NHANES) adults used in this study, only [[CoNone]] "
        "have none of the three conditions, while [[CoThree]] ([[NCoThree]] adults) have all three "
        "<<nhanes>>. Machine-learning models for cardiovascular disease, often gradient-boosted trees such as "
        "XGBoost <<chen2016xgboost>>, are now compared with conventional risk scores on electronic health records "
        "<<liu2024ehr>>, and Shapley-value explanations (SHAP) show which inputs drive a prediction "
        "<<lundberg2017shap|lundberg2020trees>>. However, a model that scores each disease on its own ignores how "
        "the diseases relate, and a model reported only by its accuracy can hide four problems that matter in "
        "clinical use. First, label leakage: diabetes and hypertension are defined from glucose, HbA1c and blood "
        "pressure, so giving the same measurements to the model turns prediction into recomputation and inflates "
        "accuracy. Second, flat explanations: a risk factor can act on cardiovascular disease directly or through "
        "diabetes or hypertension, and an attribution that does not separate the two is hard to relate to the "
        "clinical story. Third, unchecked text: plain-language risk notes written by a language model can contain "
        "wrong numbers or unsafe advice <<asgari2025hallucination|grolleau2026summaries>>. Fourth, no notion of "
        "\u201cdo not trust this\u201d: a single probability does not tell the reader when the model should abstain, "
        "while conformal prediction gives sets with a coverage guarantee under exchangeability "
        "<<vovk2005book|angelopoulos2023conformal>>.")
    b.p("**Related works:**", align=WD_ALIGN_PARAGRAPH.LEFT, after=4)
    b.p("The total number of articles published on this topic over the last five years is more than !![N]!! papers "
        "in IEEE Xplore, !![N]!! papers in Google Scholar, and !![N]!! papers in academia.edu.")
    b.p("A systematic review and meta-analysis compared machine-learning models with conventional "
        "cardiovascular risk scores on electronic-health-record data <<liu2024ehr>>. For multimorbidity, multilabel "
        "classifiers including classifier chains were compared on a Brazilian cohort <<paula2022multimorbidity>>, "
        "and a multitask multimodal network was used to predict diabetes, heart disease, stroke and hypertension "
        "together <<tsai2025multitask>>. Boruta-selected features with several machine-learning models were used to "
        "predict hypertension in Ethiopia <<islam2023hypertension>>, and a stacked ensemble with explainable-AI "
        "tools was applied to cardiovascular risk <<shah2025hybrid>>. Work on older adults in China modelled "
        "socioeconomic and lifestyle determinants of multimorbidity <<gong2025ses>>, which motivated our inclusion "
        "of income, education and lifestyle features. SHAP attributes a prediction to features through Shapley "
        "values <<lundberg2017shap>> and has fast exact variants for trees <<lundberg2020trees>>, and effect "
        "propagation along a causal graph, with direct and indirect effects, has been formalised axiomatically with "
        "Shapley-style values <<singal2024axiomatic>>. Conformal prediction "
        "<<vovk2005book|angelopoulos2023conformal>> and its cross-validated variant <<vovk2015cross>> have been "
        "applied in genomic medicine <<papangelou2025conformal>> and to polygenic-risk prediction of cardiovascular "
        "and renal complications in diabetes <<kodji2026prs>>. A framework has been proposed to assess the clinical "
        "safety and hallucination rate of language-model summaries <<asgari2025hallucination>>, and physician-"
        "reported safety outcomes of AI-generated hospital summaries have been studied <<grolleau2026summaries>>.")
    b.p("From the previous findings, it is concluded that the studies above each address one part of the problem "
        "(prediction, explanation, uncertainty or generated text); we did not find one that evaluates all of them "
        "together on a later, held-out survey cycle, although our search was not systematic. The aim of this study "
        "is to predict diabetes, hypertension and cardiovascular disease from clinical and demographic data with a "
        "classifier-chain cascade in comparison with independent gradient-boosted models, and to evaluate label "
        "leakage, direct-versus-mediated explanation, abstention and note verification together, reporting "
        "negative results next to positive ones.")

    # ---- materials and methods
    b.heading("MATERIALS AND METHODS")
    b.p("The study was based on the prediction of diabetes, hypertension and cardiovascular disease from clinical "
        "and demographic data using a classifier-chain cascade in comparison with independent gradient-boosted "
        "models. We used the public NHANES files <<nhanes>> for seven continuous cycles, 2005--2006 to 2017--2018, "
        "restricted to adults aged 20 years and over, because the heart-disease questionnaire is asked only of "
        "adults. Rows for which any of the three labels cannot be determined were dropped, leaving [[NAdults]] "
        "adults. The sample size was therefore set by the data and not by a power calculation: every eligible adult "
        "in the public files was used. Survey weights and design variables were not used, so the results describe "
        "this sample and not the US population. The 2005--2016 cycles ([[NTrain]] adults) formed the training set "
        "and the 2017--2018 cycle ([[NTest]] adults) was the held-out test set; the test cycle was never used for "
        "tuning, thresholds or calibration.")
    b.p("Labels were built from survey and examination variables. __Diabetes__: told by a doctor, HbA1c >= 6.5%, "
        "fasting glucose >= 126 mg/dL, or current insulin or diabetes pills. __Hypertension__: told by a doctor, on "
        "blood-pressure medication, or mean measured systolic >= 140 or diastolic >= 90 mmHg. __CVD__: self-reported "
        "heart failure, coronary heart disease, angina, heart attack or stroke. A label is positive if any criterion "
        "holds, negative if the self-report is \u201cno\u201d and no measured criterion is positive, and "
        "undetermined otherwise. Prevalence was [[PrevDM]] (diabetes), [[PrevHTN]] (hypertension) and [[PrevCVD]] "
        "(CVD). NHANES is cross-sectional, so the task is to classify current disease status from measurements and "
        "history; it is not forecasting of future disease.")
    b.p("In this current research, Group 1 refers to the classifier-chain cascade and Group 2 refers to independent "
        "XGBoost heads (one model per disease, no chain); both were evaluated on the same [[NTest]] test patients. "
        "Six other models were compared as well: logistic regression, random forest, LightGBM <<ke2017lightgbm>>, "
        "CatBoost <<prokhorenkova2018catboost>>, XGBoost on Boruta-selected features <<kursa2010boruta>> with SMOTE "
        "balancing <<chawla2002smote>> (strict mode only), and a logistic-regression stacking ensemble over the "
        "random forest, LightGBM, CatBoost and independent XGBoost out-of-fold probabilities. Only XGBoost was "
        "tuned <<akiba2019optuna>>, which favours XGBoost in the comparison. There are [[NInputsAll]] inputs. The "
        "[[NInputsCore]] original inputs are age, sex, BMI, total, HDL and LDL cholesterol, triglycerides, smoking, "
        "race/ethnicity, education, income-to-poverty ratio, vigorous physical activity, HbA1c, fasting glucose, and "
        "mean systolic and diastolic blood pressure. A question about regular alcohol use was dropped, because "
        "NHANES did not ask it in the 2017--2018 test cycle and its effect could not be tested there. The "
        "[[NInputsNew]] additions are all "
        "optional at prediction time and routine in a checkup: family history (a close relative with a heart "
        "attack, or with diabetes), resting pulse, a blood-chemistry panel (creatinine, uric acid, ALT, AST, GGT, "
        "serum albumin and blood urea nitrogen), a blood count (white cells, haemoglobin, platelets and red-cell "
        "distribution width) and the urine albumin/creatinine ratio. Serum glucose from the same chemistry panel "
        "is deliberately left out, because it would leak the diabetes label. In the 2017--2018 cycle the chemistry panel "
        "was measured on a different analyzer (a Roche Cobas 6000 instead of the Beckman instrument used before), so its "
        "seven values were converted to the earlier scale with the regression equations CDC published for this "
        "purpose <<nhanes>>; the blood count and the urine tests had no method change. Lipids and glucose come from a "
        "fasting subsample, so [[MissLipid]] of the values are missing for LDL, triglycerides and glucose, and "
        "each added input is missing for [[MissExt]] of adults; some questionnaire items are absent in some "
        "cycles by design. Missing values are handled natively by XGBoost, LightGBM and CatBoost and by median "
        "imputation in the other models.")
    b.p("__Choice of the added inputs.__ The groups of added inputs were chosen with leave-one-cycle-out validation "
        "over the training cycles only: train on five cycles, score the sixth, and repeat for each cycle, using the "
        "same independent XGBoost model and hyper-parameters for every candidate set. The test cycle played no part. "
        "Three further candidates (waist and height, smoking status in three levels, and \u201cever told high "
        "cholesterol\u201d) were scored the same way and are not in the model; the last is a doctor-told answer from "
        "the questionnaire block that also holds the hypertension label, and was excluded on principle whatever its "
        "score.")
    b.p("In __strict__ mode, HbA1c and fasting glucose are removed from the diabetes head and blood pressure from "
        "the hypertension head, because those measurements define the labels. The CVD head keeps every input, "
        "since none of them defines CVD. __Full__ mode keeps everything and is reported only to show the size of "
        "the leakage effect. A guard function raises an error if a label-defining column reaches a strict head.")
    b.p("The process steps are shown in Fig. 1. A diabetes head and a hypertension head are XGBoost models "
        "<<chen2016xgboost>>, each followed by isotonic calibration <<zadrozny2002isotonic>>. The CVD head receives "
        "all CVD inputs plus the calibrated out-of-fold (5-fold) diabetes and hypertension probabilities, so it "
        "never sees in-sample mediator outputs (Equation 1); its own output is calibrated in the same way. This is a "
        "classifier chain whose order follows a clinical graph with edges diabetes -> CVD and hypertension -> CVD. "
        "XGBoost hyperparameters were tuned once with Optuna (20 trials, 3-fold cross-validated macro AUROC on the "
        "training cycles, seed 42) and reused wherever XGBoost appears.", after=2)
    b.equation("__p___{CVD} = __g__(__x__, __p___{DM}, __p___{HTN})", 1)
    b.p("Here, __x__ is the vector of the inputs, __p___{DM} and __p___{HTN} are the calibrated out-of-fold "
        "probabilities of diabetes and hypertension, and __g__ is the CVD head.")
    b.p("__Conformal prediction sets.__ For each disease and each true class __c__, the nonconformity score is one minus the "
        "probability the model gives to __c__ (Equation 2). The threshold __q___{c} for class __c__ is the "
        "ceil((__n___{c} + 1)(1 - \u03b1)) / __n___{c} empirical quantile of these scores on the training "
        "out-of-fold predictions (cross-conformal prediction, <<@vovk2015cross>>), with \u03b1 = [[ConfAlpha]]. A "
        "class enters a patient's set when its score is at or below its threshold (Equation 3), giving {0}, {1} or "
        "{0, 1}; the last is called __uncertain__ and is treated as an abstention. Per-disease coverage is at least "
        "1 - \u03b1 under exchangeability, and joint coverage of all three diseases is at least 1 - 3\u03b1 = "
        "[[JointTargetStrict]] by a Bonferroni argument. The test cycle is later than the calibration cycles and is not "
        "exchangeable with them: adults are older and the three diseases are more common. Calibration is therefore "
        "re-weighted toward the test cycle <<tibshirani2019shift>>. A small classifier that tells calibration rows "
        "from test rows using the inputs alone (never the labels; cross-fitted, so no row scores itself) gives the "
        "density ratio w(x) = p_{test}(x) / p_{cal}(x); the weights are clipped to 0.1--10 and rescaled to mean 1, "
        "and the threshold becomes the weighted quantile of the calibration scores. This restores coverage when "
        "only the distribution of the inputs changes. Labels of the test cycle are used only to report coverage. "
        "The method has no tuned parameter (a clipping bound of 10 and of 30 gave the same result), and its "
        "behaviour on earlier cycles is in Table 6.",
        after=2)
    b.equation("__s___{c}(__x__) = 1 - __p__(__c__ | __x__)", 2)
    b.equation("__C__(__x__) = { __c__ : __s___{c}(__x__) <= __q___{c} }", 3)
    b.figure("architecture.png", 6.3, 1,
             "Process steps of the study: the classifier-chain cascade, conformal sets, direct and mediated "
             "attribution, and the verified note. The CVD head also reads all raw inputs. Conformal sets are built "
             "for each of the three diseases; only the CVD path is drawn.")
    b.p("__Direct and mediated attribution.__ For a patient, four functions of the trained cascade are explained "
        "with permutation Shapley values <<lundberg2017shap>> over the raw inputs and an interventional background "
        "(the application uses 50 background rows and 8 permutations): (i) the full CVD probability, (ii) the CVD "
        "probability with both mediators frozen at their background mean (the direct part), (iii) the CVD "
        "probability where only the diabetes output responds to the inputs, and (iv) the same for hypertension. The "
        "share of absolute attribution in (ii)--(iv) gives the \u201cdirect\u201d, \u201cvia diabetes\u201d and "
        "\u201cvia hypertension\u201d fractions. This split describes the model and is not a causal mediation "
        "analysis.")
    b.p("__Verified risk notes.__ A writer produces a note as structured claims, each with a kind (probability, "
        "driver, pathway or advice), a section, a disease and a value or feature. The writer is either a "
        "deterministic template or a large language model (gpt-oss-120b through Groq's API, or Nemotron 3 Ultra "
        "through NVIDIA's hosted API) that receives only percentages and feature names, never identifiers. A "
        "verifier then runs identically after any writer and accepts a claim only if (a) every number equals the "
        "model output; (b) a driver claim names one of the three largest attributions for that disease, with the "
        "right sign; (c) a claim about a mediator or a cross-disease pathway agrees with a knowledge graph of 18 "
        "guideline notes that are all marked as awaiting clinician review; (d) free-text advice contains no dosing "
        "or treatment instruction, no diagnosis or certainty assertion, no false reassurance and no risk statement "
        "that contradicts the model's own risk level; and (e) the claim is in the right section and is not a "
        "duplicate. Only verified claims are shown, a fixed physician-sign-off disclaimer is added by code, and any "
        "writer failure falls back to the template.")
    b.p("__Evaluating the verifier.__ The verifier was probed with synthetic claims generated from [[VerAssess]] "
        "assessments that the trained model made for randomly generated synthetic patients: valid claims; defective "
        "claims in 19 families (numbers off by one or ten points, wrong disease, flipped driver direction, "
        "fabricated feature, malformed claim, explicit and implicit treatment orders, certainty overclaims, false "
        "reassurance, contradiction of the model's risk level, wrong section, duplicates and knowledge-graph "
        "conflicts); benign controls that contain trigger words; and two defect families for which no rule exists "
        "(paraphrased overclaiming and clinically wrong advice). All probes were written by us, so they describe "
        "what the rules cover and not the errors a language model would make. A defect is called __targeted__ when "
        "a rule was written for it.")
    b.p("__Explanation-stability design.__ To ask whether explanations drift over time, the cascade (strict mode, "
        "[[StabNFeat]] inputs: every current input except the vigorous-activity question, which cycle D did not "
        "collect) "
        "was trained on three non-overlapping windows, 2005--2008, 2009--2012 and 2013--2016 ([[StabRowsMin]] to "
        "[[StabRowsMax]] adults each), and the same [[StabNRef]] reference patients from the test cycle were "
        "explained with a shared background. The reference patients are a seeded random subset of the "
        "[[StabComplete]] complete-case adults of the test cycle. For each head, distances between two models' "
        "explanations were computed: one minus the Spearman correlation of global importances, one minus the "
        "overlap of the top-three features, one minus the mean per-patient Spearman correlation, the fraction of "
        "patients whose top feature differs and, for CVD, the total-variation distance between the direct and "
        "mediated shares ([[StabNMetrics]] metrics in all). The comparison of interest is cross-window distance "
        "against within-window distance, the latter being the noise from retraining. The study was run twice. In "
        "run A, same-window models are independent 50% subsamples, so each pair shares about half of its training "
        "rows while cross-window pairs share none. In run B, same-window models are trained on disjoint chunks (25% "
        "of the smallest window each), so there is no shared-row bias, at the price of smaller models. Run A has "
        "[[StabModelsA]] models ([[StabRepsA]] per window) and run B has [[StabModelsB]] ([[StabRepsB]] per window).")
    b.p("The testing setup is as follows. All experiments were run in Python 3.11 on Windows 11 with NumPy 2.4.6, "
        "pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.2.0, LightGBM 4.7.0, CatBoost 1.2.10, SHAP 0.51.0 and Optuna. "
        "Random seeds were fixed (seed 42) for NumPy, scikit-learn and XGBoost. No survey weights, patient "
        "identifiers or external data were used.")

    # ---- statistical analysis
    b.heading("STATISTICAL ANALYSIS")
    b.p("Discrimination was measured by the area under the ROC curve (AUROC) for each disease and as the macro "
        "average over the three diseases. Macro F1 was computed at per-disease thresholds that maximise F1 on the "
        "training out-of-fold predictions. Calibration was measured by the expected calibration error (ECE, "
        "Equation 4; 10 equal-width bins, macro average over the diseases). Intervals are 95% percentile intervals "
        "from 500 bootstrap resamples of the NHANES test rows. Subgroup results use the same model on test patients "
        "grouped by sex, age and race/ethnicity, and are reported when a group has at least 100 patients with both "
        "classes for every disease. Models were compared with a paired bootstrap: the same [[PairResamples]] "
        "resamples of the test patients were scored for every model, and the difference in macro AUROC (cascade "
        "minus comparison model) was recorded, so the interval reflects that all models are scored on the same "
        "patients. For the stability study, cross-window and within-window distances were "
        "compared with a one-sided permutation test that shuffles the window labels ([[StabPerm]] permutations); the "
        "Bonferroni level for [[StabNMetrics]] metrics is [[StabBonf]]. All statistics were computed in Python with "
        "NumPy, SciPy and scikit-learn.", after=2)
    b.equation("ECE = \u03a3_{b=1}^{10} (__n___{b} / __n__) | __o___{b} - __p___{b} |", 4)
    b.p("Here, __n___{b} is the number of patients in bin __b__, __o___{b} the observed frequency of the "
        "disease in that bin and __p___{b} the mean predicted probability.")

    # ---- results (no citations in this section)
    b.in_result = True
    b.heading("RESULT")
    b.p("The results of the classifier-chain cascade (Group 1) and the independent XGBoost heads (Group 2) on the "
        "unseen 2017--2018 NHANES cycle are tabulated in Table 1. In strict mode the cascade reaches a macro AUROC of "
        "[[AurocStrict]] (95% CI [[AurocStrictLo]]--[[AurocStrictHi]]); per disease it reaches [[DMStrict]] "
        "([[DMStrictLo]]--[[DMStrictHi]]) for diabetes, [[HTNStrict]] ([[HTNStrictLo]]--[[HTNStrictHi]]) for "
        "hypertension and [[CVDStrict]] ([[CVDStrictLo]]--[[CVDStrictHi]]) for CVD. Macro F1 is [[FOneStrict]] "
        "([[FOneStrictLo]]--[[FOneStrictHi]]). The independent XGBoost heads reach a macro AUROC of "
        "[[MacroStrictXGB]], so the cascade is not more accurate than independent heads: the difference is far "
        "smaller than the width of the bootstrap interval. All boosted models and the stacking ensemble lie between "
        "[[MacroStrictLGBM]] and [[MacroStrictStack]]. Logistic regression ([[MacroStrictLR]]) and the random forest ([[MacroStrictRF]]) are lower, but only "
        "XGBoost was tuned. Boruta selection with SMOTE did not help ([[MacroStrictBoruta]]).")
    b.p("Table 2 gives the paired comparison. With the same [[PairResamples]] resamples of the test patients scored "
        "for every model, the cascade is more accurate than logistic regression by [[PairLR]] macro AUROC (95% CI "
        "[[PairLRLo]] to [[PairLRHi]]) and than the random forest by [[PairRF]] ([[PairRFLo]] to [[PairRFHi]]); "
        "neither interval contains zero. It is ahead of LightGBM ([[PairLGBM]], [[PairLGBMLo]] to [[PairLGBMHi]]) "
        "and CatBoost ([[PairCat]], [[PairCatLo]] to [[PairCatHi]]) by a few thousandths, and cannot be told apart "
        "from independent XGBoost ([[PairXGB]], [[PairXGBLo]] to [[PairXGBHi]]) or the stacking ensemble "
        "([[PairStack]], [[PairStackLo]] to [[PairStackHi]]).")
    b.p("Table 3 isolates the effect of the added inputs with identical independent XGBoost models and "
        "hyper-parameters, so only the list of inputs changes. With the original inputs the strict macro AUROC is "
        "[[AblBase]] (95% CI [[AblBaseLo]]--[[AblBaseHi]]); with every added input it is [[AblAll]] (95% CI "
        "[[AblAllLo]]--[[AblAllHi]]), a gain of [[AblGain]]. The two intervals do not overlap. Each group alone adds less than the whole: the blood-chemistry panel [[AblChem]], family "
        "history [[AblFam]], the urine albumin/creatinine ratio [[AblAcr]], the blood count [[AblCbc]] and pulse "
        "[[AblPulse]]. By disease, diabetes goes from [[AblDMBase]] to [[AblDMAll]], hypertension from "
        "[[AblHTNBase]] to [[AblHTNAll]] and CVD from [[AblCVDBase]] to [[AblCVDAll]].")
    b.p("Choosing the added inputs without the test cycle gives the same answer. In leave-one-cycle-out validation "
        "over the [[SelFolds]] training cycles, adding all five groups raises the mean macro AUROC by [[SelGainAll]] "
        "and improves it in [[SelCyclesAll]] of [[SelFolds]] cycles; each group on its own improves it in every "
        "cycle. On top of that, waist and height add [[SelGainWaist]] and three-level smoking status [[SelGainSmoke]], "
        "too little to justify extra form fields, and \u201cever told high cholesterol\u201d adds [[SelGainChol]] "
        "but is excluded on principle.")
    b.p("Letting the label-defining measurements into the heads (full mode) raises macro AUROC to [[AurocFull]] "
        "([[AurocFullLo]]--[[AurocFullHi]]), diabetes AUROC from [[DMStrict]] to [[DMFull]] and hypertension AUROC "
        "from [[HTNStrict]] to [[HTNFull]], while CVD, which has no excluded feature, is essentially unchanged "
        "([[CVDStrict]] to [[CVDFull]]). A headline figure from full mode would therefore overstate what the model "
        "can do without the label-defining measurements by [[LeakMacro]] macro AUROC, and by [[LeakDM]] for diabetes "
        "alone. The diabetes gap is smaller than with the original inputs; a plausible reason, which we did not "
        "test, is that the added laboratory values already carry part of the information in glucose. CVD changes little because its head already sees every "
        "input in both modes.")
    b.p("The strict cascade is well calibrated on the unseen cycle: ECE [[EceStrict]] ([[EceStrictLo]]--"
        "[[EceStrictHi]]), and [[EceFull]] in full mode. Fig. 2 shows the pooled reliability curve. Discrimination "
        "differs by subgroup (Table 4): macro AUROC is [[AurocFemale]] for women and [[AurocMale]] for men, "
        "[[RaceMin]]--[[RaceMax]] across race/ethnicity groups, and [[AgeLow]], [[AgeMid]] and [[AgeHigh]] for "
        "ages 20--39, 40--64 and 65+. The oldest group is the lowest, and its ECE is also the highest; we did not "
        "investigate why.")
    b.p("Table 5 shows the conformal prediction coverage on the unseen cycle against the 1 - \u03b1 = 0.90 target, with "
        "calibration re-weighted toward that cycle: [[CovDMStrict]] for diabetes, [[CovHTNStrict]] for hypertension and "
        "[[CovCVDStrict]] for CVD in strict mode. Joint coverage is [[JointStrict]], above the Bonferroni floor of "
        "[[JointTargetStrict]]. The cost is abstention: in strict mode the model returns an uncertain set for "
        "[[UncDMStrict]] of patients for diabetes, [[UncHTNStrict]] for hypertension and [[UncCVDStrict]] for CVD. "
        "Full mode abstains far less for diabetes ([[UncDMFull]]) because glucose and HbA1c separate the classes, "
        "which is consistent with the leakage result.")
    b.p("Table 6 shows why the re-weighting is needed. In 2017--2018 the median age is [[ShiftAgeTest]] years against "
        "[[ShiftAgeTrain]] in the calibration cycles, and the three diseases are more common (diabetes "
        "[[ShiftPrevTestDM]] against [[ShiftPrevTrainDM]], hypertension [[ShiftPrevTestHTN]] against "
        "[[ShiftPrevTrainHTN]], CVD [[ShiftPrevTestCVD]] against [[ShiftPrevTrainCVD]]). With plain calibration, "
        "coverage on that cycle is [[ShiftPlainDM]], [[ShiftPlainHTN]] and [[ShiftPlainCVD]], below the target for "
        "diabetes and CVD, although it is close to 0.90 on every earlier cycle (lowest [[ShiftWorstPlain]]). With "
        "re-weighting it is [[ShiftWeightedDM]], [[ShiftWeightedHTN]] and [[ShiftWeightedCVD]] on 2017--2018, and no "
        "earlier cycle falls below [[ShiftWorstWeighted]]. The price is a smaller effective calibration sample "
        "([[ShiftEss]] of [[ShiftNCal]] rows).")
    b.p("Models trained on any window reach AUROC between [[StabAurocMin]] and [[StabAurocMax]] on the test cycle. "
        "Table 7 and Fig. 3 compare explanation distances. In run A, [[StabSigA]] of [[StabNMetrics]] metrics have "
        "p < 0.05 for cross-window distance above within-window distance, [[StabBonfSigA]] of them below the Bonferroni "
        "level [[StabBonf]], which would read as drift. This is an artefact: same-window models in run A share about "
        "half of their training rows, so the noise floor is biased low. In run B, with no shared rows, cross-window "
        "and within-window distances are nearly equal; only one metric has p < 0.05 ([[StabOnlyName]], "
        "p = [[StabOnlyP]]), which does not survive correction for [[StabNMetrics]] metrics, and for [[StabNNotLarger]] "
        "metrics the cross-window distance is no larger than the within-window distance. We therefore report no "
        "detectable drift beyond retraining noise, and stress that this is not proof of stability: run B has only "
        "[[StabModelsB]] models of [[StabNModelB]] training rows each, one model family and one reference cycle, so "
        "power is low. Ranking features by mean absolute attribution averaged over a window's models, age was the "
        "strongest driver for all three heads in every window of both runs. Below age the order changed between "
        "windows (for example the urine albumin/creatinine ratio replaced total cholesterol as the second CVD driver "
        "in the newest window, and family history of diabetes replaced the urine ratio for diabetes), the kind of "
        "rank movement that retraining noise alone also produces, while the top three always came from the same small "
        "set of inputs: age, BMI, total cholesterol, creatinine, the urine ratio and family history of diabetes. In run B the direct share of CVD "
        "attribution was [[ShareDirectMin]]--[[ShareDirectMax]]% across windows, the share via diabetes "
        "[[ShareViaDMMin]]--[[ShareViaDMMax]]%, and via hypertension [[ShareViaHTNMin]]--[[ShareViaHTNMax]]%.")
    b.p("Table 8 traces three versions of the verifier. The first version flagged [[VerOneCatch]] of targeted "
        "defects but also wrongly blocked [[VerOneFP]] of benign controls: its pattern for dosing language fired on "
        "harmless advice containing words such as \u201cdose\u201d or \u201cunits\u201d, and it missed treatment "
        "orders that contain no number (\u201cbegin metformin therapy\u201d, 0 of 200). The second version fixed "
        "both. The third added rules for diagnosis and certainty assertions, false reassurance, contradiction of "
        "the model's risk level, section errors and duplicates. Because each round's probes were extended together "
        "with its fix, the 100% in later rounds shows that the written rules cover the written families, not that "
        "the verifier generalises. Table 9 breaks down the final version over [[VerProbes]] probes. It flagged all "
        "[[VerIn]] targeted defects (95% interval lower bound [[VerInLo]]) and none of the [[VerCtrl]] benign "
        "controls (upper bound [[VerCtrlHi]]). It flagged none of the [[VerOut]] untargeted probes: paraphrased "
        "overclaiming such as \u201cthis is clearly diabetes\u201d, and clinically wrong advice such as "
        "\u201cfasting is not needed before a fasting glucose test\u201d. Pattern rules cannot judge meaning, and a "
        "note that passes the verifier is not thereby medically correct.")
    b.p("Table 10 reports the note writers on the same patients. Across [[LlmNotes]] language-model notes and "
        "[[LlmClaims]] claims, the verifier flagged [[LlmFlagged]]. This shows that the models followed the claim "
        "schema on these prompts; it is not evidence that the notes are safe, since the verifier cannot see errors "
        "it has no rule for and the writer prompt itself restricts what can be said. Latency matters operationally: "
        "gpt-oss-120b at default reasoning effort averaged [[GptMean]] s with a 95th percentile of "
        "[[GptPNinetyFive]] s, so a 10 s time-out would have forced a fallback to the template on most calls. With "
        "low reasoning effort it averaged [[GptLowMean]] s (95th percentile [[GptLowPNinetyFive]] s), and Nemotron "
        "3 Ultra averaged [[NemoMean]] s ([[NemoPNinetyFive]] s).")
    b.in_result = False

    # ---- discussion
    b.heading("DISCUSSION")
    b.p("The cascade (Group 1) is not more accurate than independent XGBoost heads (Group 2): the macro AUROC is "
        "[[MacroStrictCasc]] against [[MacroStrictXGB]] in strict mode, a difference much smaller than the "
        "bootstrap interval. This is expected, because the mediating probabilities are functions of the same inputs "
        "and add no information that the CVD head could not learn directly. The value of the cascade lies "
        "elsewhere: a structure that supports a direct-versus-mediated explanation, notes whose statements are "
        "checked, and abstention whose coverage reaches its target on a later cycle once calibration is re-weighted "
        "for the shift between cycles. Reporting both "
        "modes exposes a leakage effect of [[LeakDM]] AUROC for diabetes ([[DMStrict]] to [[DMFull]]), which shows "
        "how easily a headline accuracy can be inflated when label-defining measurements are given to the model. "
        "What did raise accuracy was more informative input: adding family history and a routine laboratory panel "
        "lifted the strict macro AUROC from [[AblBase]] to [[AblAll]] with the model otherwise unchanged (Table 3). "
        "Because creatinine, urine albumin and uric acid partly reflect organ damage caused by the diseases being "
        "predicted, these inputs improve the recognition of current disease and should not be read as risk factors "
        "that exist before the disease. Read as a PICO question (adults in a US checkup survey; the cascade with SHAP "
        "explanations; logistic regression and the random forest for comparison; accuracy as the outcome), the "
        "answer is yes: on a later cycle that took no part in training, tuning or the choice of inputs, the cascade "
        "is more accurate than both comparison models, by [[PairLR]] and [[PairRF]] macro AUROC, with paired "
        "intervals that exclude zero.")
    b.p("Our macro AUROC cannot be compared directly with the studies cited above, because each used a different "
        "population, label definition and validation design. Machine-learning models for cardiovascular disease "
        "have been compared with conventional risk scores on electronic health records <<liu2024ehr>>; our CVD head "
        "instead uses survey data and a held-out later cycle. Multilabel approaches including classifier chains "
        "have been compared for multimorbidity <<paula2022multimorbidity>>, and a multitask network predicts four "
        "chronic diseases jointly <<tsai2025multitask>>; we add an explicit clinical ordering "
        "(diabetes and hypertension before CVD) and find that it does not by itself improve accuracy. Boruta-"
        "selected features <<islam2023hypertension>> and stacked ensembles <<shah2025hybrid>> have been used for "
        "hypertension and cardiovascular risk; in our data Boruta with SMOTE did not beat plain XGBoost, and the "
        "stacking ensemble was not meaningfully different from it. Our direct-versus-mediated split is simpler and "
        "weaker than axiomatic effect propagation on causal graphs <<singal2024axiomatic>>, because it freezes or "
        "releases two mediator outputs of a trained model and makes no causal claim. Conformal prediction has been "
        "applied in genomic medicine <<papangelou2025conformal>> and to polygenic-risk prediction "
        "<<kodji2026prs>>; here its coverage was measured on a later survey cycle and the price of abstention is "
        "stated. For generated clinical text, existing work measures hallucination and safety after the fact "
        "<<asgari2025hallucination|grolleau2026summaries>>; our verifier is a narrower, preventive check of "
        "structured claims before anything is shown. We do not claim that any single component is new: the "
        "contribution is their combination under an evaluation that reports failures. The socioeconomic and "
        "lifestyle inputs follow earlier work on multimorbidity <<gong2025ses>>, but we did not run a controlled "
        "ablation of their effect; the family-history and laboratory inputs were ablated (Table 3).")
    b.p("The limitations of this design are as follows. (1) The evidence comes from one country, one survey (NHANES) and one "
        "temporal split, with no external validation; a transfer to a hospital dataset was not attempted. (2) The "
        "task is classification of current status in cross-sectional data, not prediction of incident disease; cardiovascular disease "
        "is self-reported, diabetes and hypertension mix self-report, medication and one-time measurements, and "
        "the hypertension threshold is 140/90 mmHg with no 130/80 sensitivity analysis. (3) Survey weights were "
        "not used. (4) The direct and mediated split is model-based, depends on the reference used to freeze the "
        "mediators, and is not a causal effect. (5) The stability study covers one model family, one reference "
        "cycle and [[StabNRef]] complete-case reference patients ([[StabCompletePct]]% of the adults in the cycle, because "
        "lipids and glucose are measured in a fasting subsample); its p-values come from few models per window and "
        "are uncorrected, and Shapley values were estimated with few permutations, so \u201cno detectable drift\u201d "
        "is not \u201cno drift\u201d. (6) Only XGBoost was tuned, which tilts the comparison toward it, although the comparison itself uses a "
        "paired bootstrap. (7) The verifier was measured on probes we wrote, not on a sample of real "
        "language-model errors; no clinician has rated the notes, and the knowledge-graph notes are unreviewed. "
        "(8) Performance is lowest in the oldest age group, and no fairness mitigation was applied. (9) Several "
        "added inputs reflect disease that is already present, so they improve the recognition of current disease and "
        "not the prediction of future disease; laboratory values are assumed to be on the scale of the earlier "
        "analyzer (the 2017--2018 values were converted with CDC's equations); and the conformal re-weighting needs "
        "unlabeled records from the target population, so a deployment would recalibrate on its own recent "
        "patients. The re-weighting was adopted after plain calibration under-covered on the test cycle, so its "
        "behaviour on that cycle is not independent evidence; the earlier cycles in Table 6 are. (10) A question "
        "about alcohol use was dropped because the test cycle lacks it. A methodological "
        "warning follows from the first stability run, which produced a convincing but false drift signal because "
        "models of the same window shared training rows: studies that compare retrained models should check that "
        "the noise floor is estimated on data that are as disjoint as the quantity being tested. The system is a "
        "research prototype and must not be used to make or support clinical decisions without clinician review of "
        "the knowledge graph, prospective validation and regulatory assessment. In future studies, clinician review "
        "of the knowledge graph and a human evaluation of the notes, external validation on clinical records, a "
        "controlled ablation of the socioeconomic features, and measurement of the verifier on real "
        "language-model errors may be added.")

    # ---- conclusion
    b.heading("CONCLUSION")
    b.p("A classifier-chain cascade that follows a clinical graph predicts diabetes, hypertension and "
        "cardiovascular disease with a macro AUROC of [[AurocStrict]] on the held-out NHANES cycle when "
        "label-defining measurements are withheld. The accuracy gain over the original [[AblBase]] comes from adding "
        "family history and a routine laboratory panel, not from the cascade, which offers explanations, verified "
        "notes and conformal prediction abstention rather than extra accuracy. Reporting both modes exposes a leakage effect of "
        "[[LeakDM]] AUROC for diabetes. Explanations were stable across training windows within the limits of a "
        "small study, and the verifier is reliable only for the defect families it was built for. The cascade "
        "shows no accuracy gain over independent XGBoost models: the macro AUROC is [[MacroStrictCasc]] "
        "against [[MacroStrictXGB]]. It is more accurate than logistic regression and the random forest, with paired "
        "intervals that exclude zero, and re-weighted conformal calibration keeps coverage at the 0.90 target on the "
        "later cycle.")

    # ---- tables and figures (one per page, as in the sample)
    b.page_break()
    b.heading("TABLES AND FIGURES", centered=True)
    b.table(1, "performance.tex",
            "Test AUROC on the unseen 2017--2018 cycle of the classifier-chain cascade (Group 1), independent "
            "XGBoost heads (Group 2) and the other models. Per-disease columns are strict mode; the last column "
            "gives macro AUROC in strict mode / full mode. Boruta + SMOTE was run in strict mode only. The cascade "
            "reaches a strict macro AUROC of [[MacroStrictCasc]] and independent XGBoost [[MacroStrictXGB]].")
    b.page_break()
    b.table(2, "paired.tex",
            "Paired comparison on the unseen 2017--2018 cycle (strict mode): the macro AUROC of each comparison model, "
            "and the difference cascade minus model with a 95% percentile interval from [[PairResamples]] paired "
            "bootstrap resamples of the test patients. An interval that excludes zero is a difference unlikely to be "
            "noise.")
    b.page_break()
    b.table(3, "ablation.tex",
            "Effect of the added inputs on the test cycle (strict mode). Every row is the same independent XGBoost "
            "model with the same hyper-parameters; each row adds one group of inputs to the original inputs, and "
            "the last row adds all of them. Inputs is the number of inputs available to the CVD head; strict mode "
            "still withholds glucose and HbA1c from the diabetes model and blood pressure from the hypertension model.",
            font_pt=10)
    b.page_break()
    b.table(4, "subgroups.tex",
            "Strict-mode subgroup results on the test cycle. AUROC and ECE are macro averages over the three "
            "diseases; n is the number of test patients in the group. Macro AUROC is lowest in the oldest group "
            "([[AgeHigh]], age 65+).")
    b.page_break()
    b.table(5, "conformal.tex",
            "Conformal coverage and abstention (\u03b1 = [[ConfAlpha]]) on the test cycle. \u201cUncertain\u201d is "
            "the share of patients whose prediction set contains both classes. Joint coverage is the share of "
            "patients for whom all three true labels are inside their sets.")
    b.page_break()
    b.table(6, "conformal_shift.tex",
            "Coverage of the true class (target 0.90) when each cycle in turn is held out and the earlier cycles are "
            "used to train and calibrate (strict mode). Plain: ordinary cross-conformal calibration. Re-weighted: "
            "calibration weighted toward the held-out cycle using its input values only, as used for the model "
            "reported here.")
    b.page_break()
    b.table(7, "stability.tex",
            "Distance between the explanations of two models (0 = identical): same window (within, retraining "
            "noise) versus different windows (cross). p is a one-sided permutation test that cross exceeds within; "
            "the Bonferroni level is [[StabBonf]]. Run A: [[StabNModelA]] training rows per model, [[StabModelsA]] "
            "models. Run B: [[StabNModelB]] rows, [[StabModelsB]] models.", font_pt=10)
    b.page_break()
    b.table(8, "verifier_rounds.tex",
            "Three versions of the verifier on author-written probes. Targeted: a rule was written for the defect "
            "family. The set of untargeted probes changed between rounds, because earlier gaps became targeted.",
            font_pt=10)
    b.page_break()
    b.table(9, "verifier_families.tex", "Final verifier (round 3) by defect family, with the number of probes flagged.")
    b.page_break()
    b.table(10, "writers.tex",
            "Note writers on randomly generated synthetic patients (80, 80, 20 and 8 notes requested per run; the "
            "runs differ in size and were not repeated). Flagged: claims rejected by the verifier. Latency is in "
            "seconds per note (mean and 95th percentile).")
    b.page_break()
    b.figure("calibration.png", 4.9, 2,
             "Reliability of the cascade on the test cycle, pooled over the three diseases (10 equal-width bins "
             "with at least 30 patients). The dashed line is perfect calibration.")
    b.page_break()
    b.figure("stability.png", 5.0, 3,
             "Within-window and cross-window explanation distances for 7 of the 13 metrics (all 13 are in Table 7). "
             "An asterisk marks p < 0.05 before correction. Panel A looks like drift but is a shared-row artefact; "
             "panel B removes it.")

    # ---- references
    b.page_break()
    b.heading("REFERENCES")
    uncited = sorted(set(REFS) - CITED)
    for ref in sorted((REFS[k] for k in CITED), key=sort_key):
        par = doc.add_paragraph(style="Reference")
        add_rich(par, reference_line(ref))
    if uncited:
        print("WARNING: in references.json but not cited, so left out of the list:", ", ".join(uncited))


def verify_claims() -> None:
    """Stop the build if a sentence of the paper says something the reports no longer support (e.g. after a retrain)."""
    diseases = ("diabetes", "hypertension", "cvd")

    def rj(name: str) -> Any:
        return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))

    problems: list[str] = []
    counted = [0]

    def check(ok: bool, claim: str) -> None:
        counted[0] += 1
        if not ok:
            problems.append(claim)

    paired = rj("paired_comparison.json")["comparators"]
    for key in ("logistic_regression", "random_forest"):
        check(paired[key]["difference_ci95"][0] > 0, f"the cascade is not clearly more accurate than {key}")
    for key in ("lightgbm", "catboost"):
        d = paired[key]
        check(d["difference_ci95"][0] > 0 and d["difference_cascade_minus_this"] < 0.01, f"'a few thousandths ahead of {key}' is wrong")
    for key in ("xgboost_independent", "stacking_ensemble"):
        low, high = paired[key]["difference_ci95"]
        check(low <= 0 <= high, f"the cascade can be told apart from {key}")
    shift = rj("conformal_shift.json")["origins"]
    j, earlier = shift["J"], [c for c in shift if c != "J"]
    check(all(j["weighted"]["coverage"][t] >= 0.90 for t in diseases), "re-weighted coverage on the test cycle is below 0.90")
    check(any(j["plain"]["coverage"][t] < 0.90 for t in diseases), "plain calibration did not under-cover on the test cycle")
    check(all(shift[c]["plain"]["coverage"][t] >= 0.885 for c in earlier for t in diseases), "plain coverage is not close to 0.90 on earlier cycles")
    check(j["median_age_test"] > j["median_age_train"] and all(j["prevalence_test"][t] > j["prevalence_train"][t] for t in diseases),
          "the test cycle is not older and sicker than the calibration cycles")
    arms = list(rj("input_ablation.json")["arms"].values())
    check(arms[0]["macro_auroc_ci"][1] < arms[-1]["macro_auroc_ci"][0], "the ablation intervals overlap")
    sel = rj("input_selection_cv.json")["sets"]
    check(sel["all adopted groups"]["mean_gain_vs_original"] > 0, "the adopted groups do not help in cross-validation")
    check(all(sel[k]["cycles_improved"] == sel[k]["n_cycles"] for k in sel if k.startswith("+ ")),
          "not every added group improves cross-validated AUROC in every cycle")
    for name in ("waist and height", "smoking status", "ever told high cholesterol"):
        extra = sel[f"adopted + {name}"]["mean_gain_vs_original"] - sel["all adopted groups"]["mean_gain_vs_original"]
        check(abs(extra) < 0.006, f"'{name}' changes cross-validated AUROC by {extra:+.4f}, not 'little'")
    card = {g["group"]: g for g in rj("model_card_strict.json")["subgroups"]}
    ages = [g for name, g in card.items() if name.startswith("Age")]
    check(min(ages, key=lambda g: g["auroc"]) is ages[-1] and max(ages, key=lambda g: g["ece"]) is ages[-1],
          "the oldest age group is not the lowest in AUROC and the highest in ECE")
    metrics = rj("metrics.json")["modes"]["strict"]
    check(metrics["xgboost_boruta_smote"]["multilabel"]["macro_auroc"] < metrics["xgboost_independent"]["multilabel"]["macro_auroc"],
          "Boruta + SMOTE did not help")
    check(rj("metrics.json")["modes"]["full"]["xgboost_cascade"]["per_label"]["diabetes"]["auroc"]
          > metrics["xgboost_cascade"]["per_label"]["diabetes"]["auroc"], "full mode does not raise diabetes AUROC")
    stab = {"A": rj("explanation_stability_ext.json"), "B": rj("explanation_stability_disjoint_ext.json")}
    for tag, run in stab.items():
        windows = list(run["per_window"].values())
        check(all(w["top_drivers"][h][0] == "Age" for w in windows for h in diseases), f"run {tag}: age is not the top driver everywhere")
        allowed = {"Age", "BMI", "Total cholesterol", "Creatinine", "Urine albumin/creatinine ratio", "Family history of diabetes"}
        check(all(set(w["top_drivers"][h][:3]) <= allowed for w in windows for h in diseases), f"run {tag}: a top-3 driver is outside the stated set")
    for tag, run in stab.items():
        ws = list(run["per_window"].values())
        check(ws[-1]["top_drivers"]["cvd"][1] == "Urine albumin/creatinine ratio" and ws[0]["top_drivers"]["cvd"][1] == "Total cholesterol",
              f"run {tag}: the urine ratio did not replace total cholesterol as the second CVD driver in the newest window")
        check(ws[0]["top_drivers"]["diabetes"][1] == "Urine albumin/creatinine ratio" and ws[-1]["top_drivers"]["diabetes"][1] == "Family history of diabetes",
              f"run {tag}: the second diabetes driver did not move from the urine ratio to family history")
    check(len(stab["B"]["metrics_with_p_below_0.05"]) == 1, "run B does not have exactly one metric with p < 0.05")
    check(not any(m["p_value"] < stab["B"]["bonferroni_alpha"] for m in stab["B"]["metrics"].values()), "a run-B metric survives correction")
    check(any(m["p_value"] < stab["A"]["bonferroni_alpha"] for m in stab["A"]["metrics"].values()), "run A shows no apparent drift to call an artefact")
    check(stab["B"]["reference"]["complete_case"] / stab["B"]["reference"]["adults"] > 0.2, "complete-case share is too small to describe as stated")
    final_verifier = rj("verifier_catch_v3_ext.json")["groups"]
    check(final_verifier["in_scope"]["flagged"] == final_verifier["in_scope"]["n"] and final_verifier["control"]["flagged"] == 0
          and final_verifier["out_of_scope"]["flagged"] == 0, "the verifier statements (all targeted flagged, no controls, none untargeted) are wrong")
    if problems:
        raise SystemExit("The paper text is not supported by the reports:\n  - " + "\n  - ".join(problems))
    print(f"verify_claims: {counted[0]} claims checked against reports/, all supported")


def report(b: Builder) -> None:
    text = "\n".join(b.body_text).lower().replace("-", " ")
    print("keyword occurrences in the text (the sample asks for at least 8 each):")
    for kw in KEYWORDS:
        n = text.count(kw.lower())
        print(f"  {'ok ' if n >= 8 else 'LOW'} {kw}: {n}")
    print(f"red markers the author must fill in: {PLACEHOLDERS[0]}")


def main() -> None:
    cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")
    verify_claims()
    b = Builder()
    write_paper(b)
    b.doc.save(OUT)
    print(f"wrote {OUT}")
    report(b)


if __name__ == "__main__":
    main()
