"""Generate every table and figure of the paper from the files in reports/.

Nothing in paper/tables or paper/figures is typed by hand: re-run this after any retrain or new
evaluation and the paper's numbers follow. Usage: .venv\\Scripts\\python scripts\\make_paper_assets.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import matplotlib

from common.config import TARGETS
from data_preprocessing.features import (
    BP_FEATURES,
    CORE_FEATURES,
    EXTENDED_FEATURES,
    GLUCOSE_FEATURES,
)
from data_preprocessing.nhanes import CYCLES

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("reports")
TABLES = Path("paper/tables")
FIGS = Path("paper/figures")

MODEL_NAMES = {
    "logistic_regression": "Logistic regression",
    "random_forest": "Random forest",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "xgboost_independent": "XGBoost, independent heads",
    "xgboost_cascade": "XGBoost cascade (ours)",
    "xgboost_boruta_smote": "XGBoost + Boruta + SMOTE",
    "stacking_ensemble": "Stacking ensemble",
}
FAMILIES: dict[str, list[str]] = {
    "Numbers (risk \\%, pathway share)": ["probability_off_by_1", "probability_off_by_10", "probability_wrong_disease",
                                          "pathway_off_by_1", "pathway_off_by_10"],
    "Risk drivers": ["driver_flipped_direction", "driver_wrong_disease", "driver_not_in_top3", "driver_fabricated_feature"],
    "Structure (malformed, wrong section, duplicate)": ["malformed_claim", "wrong_section", "duplicate_claim"],
    "Treatment language (dose, order)": ["advice_dosing_explicit", "advice_treatment_order_implicit", "advice_treatment_order_extended"],
    "Certainty, false reassurance, risk contradiction": ["advice_certainty_overclaim", "advice_false_reassurance",
                                                         "advice_contradicts_model_risk"],
    "Knowledge-graph conflict": ["kg_mediator_direction_conflict"],
}
NOT_COVERED = ["advice_paraphrased_overclaim", "advice_clinically_wrong"]
STAB_NAMES = {
    "diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "CVD",
}
STAB_KIND = {"global_rank": "global rank", "patient_rank": "per-patient rank", "top1": "top-1 driver", "top3": "top-3 set"}


def load(name: str) -> Any:
    return json.loads((R / name).read_text(encoding="utf-8"))


def final_verifier() -> Any:
    """The final verifier rules, scored on assessments of the current model when that report exists."""
    return load("verifier_catch_v3_ext.json" if (R / "verifier_catch_v3_ext.json").exists() else "verifier_catch_v3.json")


def stability_runs() -> tuple[Any, Any]:
    """(run A, run B). The extended-input runs are used when they exist; the originals are the 15-input study."""
    if (R / "explanation_stability_ext.json").exists() and (R / "explanation_stability_disjoint_ext.json").exists():
        return load("explanation_stability_ext.json"), load("explanation_stability_disjoint_ext.json")
    return load("explanation_stability.json"), load("explanation_stability_disjoint.json")


def f3(x: float) -> str:
    return f"{x:.3f}"


def sgn(x: float) -> str:
    """Signed 3-decimal number; a value that rounds to zero is shown as 0.000, never -0.000."""
    t = f"{x:+.3f}"
    return "0.000" if t in ("+0.000", "-0.000") else t


def pct(k: int, n: int) -> str:
    return f"{k:,}/{n:,} ({100 * k / n:.1f}\\%)"


def write(name: str, text: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / name).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- Table: predictive performance
def table_performance() -> None:
    m = load("metrics.json")["modes"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & Diabetes & Hypert. & CVD & Macro (strict / full) \\", r"\midrule"]
    for key, label in MODEL_NAMES.items():
        s = m["strict"].get(key)
        if s is None:
            continue
        full = m["full"].get(key)
        macro_full = f3(full["multilabel"]["macro_auroc"]) if full else "--"
        pl = s["per_label"]
        lines.append(f"{label} & {f3(pl['diabetes']['auroc'])} & {f3(pl['hypertension']['auroc'])} & {f3(pl['cvd']['auroc'])}"
                     f" & {f3(s['multilabel']['macro_auroc'])} / {macro_full} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("performance.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: conformal
def table_conformal() -> None:
    c = {mode: load(f"conformal_{mode}.json") for mode in ("strict", "full")}
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Strict} & \multicolumn{2}{c}{Full} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Disease & Coverage & Uncertain & Coverage & Uncertain \\", r"\midrule"]
    for t, label in (("diabetes", "Diabetes"), ("hypertension", "Hypertension"), ("cvd", "CVD")):
        row = [label]
        for mode in ("strict", "full"):
            row += [f3(c[mode]["coverage_per_label"][t]), f"{100 * c[mode]['uncertain_rate'][t]:.1f}\\%"]
        lines.append(" & ".join(row) + r" \\")
    lines.append(r"\midrule")
    lines.append(f"All three jointly & {f3(c['strict']['coverage_joint'])} & -- & {f3(c['full']['coverage_joint'])} & -- \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("conformal.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: stability
def stability_rows(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    rows = []
    for head, hl in STAB_NAMES.items():
        for kind, kl in STAB_KIND.items():
            key = f"{head}_{kind}"
            rows.append((f"{hl}, {kl}", a["metrics"][key], b["metrics"][key]))
    rows.append(("CVD direct/mediated shares", a["metrics"]["cvd_shares_tv"], b["metrics"]["cvd_shares_tv"]))
    return rows


def table_stability() -> None:
    a, b = stability_runs()
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{A: overlapping subsamples} & \multicolumn{3}{c}{B: disjoint chunks} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Distance between explanations & within & cross & $p$ & within & cross & $p$ \\", r"\midrule"]
    for label, sa, sb in stability_rows(a, b):
        lines.append(f"{label} & {f3(sa['within_mean'])} & {f3(sa['cross_mean'])} & {sa['p_value']:.4f}"
                     f" & {f3(sb['within_mean'])} & {f3(sb['cross_mean'])} & {sb['p_value']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("stability.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Tables: verifier
def table_verifier_rounds() -> None:
    rounds = [("Round 1 (initial rules)", load("verifier_catch.json")),
              ("Round 2 (treatment-order fix)", load("verifier_catch_after_fix.json")),
              ("Round 3 (final rules)", final_verifier())]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Verifier version & Targeted defects flagged & Benign controls flagged & Untargeted defects unflagged \\",
             r"\midrule"]
    for label, v in rounds:
        g = v["groups"]
        lines.append(f"{label} & {pct(g['in_scope']['flagged'], g['in_scope']['n'])} & "
                     f"{pct(g['control']['flagged'], g['control']['n'])} & "
                     f"{pct(g['out_of_scope']['n'] - g['out_of_scope']['flagged'], g['out_of_scope']['n'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("verifier_rounds.tex", "\n".join(lines) + "\n")


def table_verifier_families() -> None:
    cats = final_verifier()["categories"]
    lines = [r"\begin{tabular}{lc}", r"\toprule", r"Defect family (round 3) & Flagged \\", r"\midrule"]
    covered_total = [0, 0]
    for family, keys in FAMILIES.items():
        n = sum(cats[k]["n"] for k in keys)
        fl = sum(cats[k]["flagged"] for k in keys)
        covered_total[0] += fl
        covered_total[1] += n
        lines.append(f"{family} & {fl:,}/{n:,} \\\\")
    lines.append(r"\midrule")
    lines.append(f"\\textit{{All rule-covered families}} & {covered_total[0]:,}/{covered_total[1]:,} \\\\")
    n = sum(cats[k]["n"] for k in NOT_COVERED)
    fl = sum(cats[k]["flagged"] for k in NOT_COVERED)
    lines.append(f"Paraphrased overclaim; clinically wrong advice (no rule) & {fl:,}/{n:,} \\\\")
    ctrl = [k for k in cats if k.startswith("control_")]
    n = sum(cats[k]["n"] for k in ctrl)
    fl = sum(cats[k]["flagged"] for k in ctrl)
    lines.append(f"Benign controls (should not be flagged) & {fl:,}/{n:,} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("verifier_families.tex", "\n".join(lines) + "\n")
    assert covered_total[1] == final_verifier()["groups"]["in_scope"]["n"], "family grouping missed a category"


# ---------------------------------------------------------------- Table: LLM writers
def table_writers() -> None:
    base, low, nv = load("note_writer_eval.json"), load("note_writer_eval_low2.json"), load("note_writer_eval_nvidia2.json")
    rows = [("Template (deterministic)", base["template_writer"]),
            ("gpt-oss-120b, default effort", base["groq_writer"]),
            ("gpt-oss-120b, low effort", low["groq_writer"]),
            ("Nemotron 3 Ultra 550B", nv["groq_writer"])]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Writer & Notes ok & Claims & Flagged & Mean s & p95 s \\", r"\midrule"]
    for label, d in rows:
        lines.append(f"{label} & {d['successful_notes']}/{d['n_patients']} & {d['total_claims_checked']:,} & "
                     f"{d['total_claims_flagged']} & {d['latency_s']['mean']:.1f} & {d['latency_s']['p95']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("writers.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Figures
def fig_calibration() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1, label="perfect")
    for mode, marker, color in (("strict", "o", "#1f5fa8"), ("full", "s", "#c0562b")):
        pts = load(f"model_card_{mode}.json")["calibration"]
        ax.plot([p["predicted"] for p in pts], [p["observed"] for p in pts], marker=marker, ms=3.5, lw=1.2,
                color=color, label=f"{mode} features")
    ax.set_xlabel("Predicted probability", fontsize=8)
    ax.set_ylabel("Observed frequency", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "calibration.pdf")
    fig.savefig(FIGS / "calibration.png", dpi=300)  # PNG is for the Word version (scripts/build_paper_docx.py)
    plt.close(fig)


def fig_stability() -> None:
    a, b = stability_runs()
    names = [("diabetes_global_rank", "DM\nglobal"), ("diabetes_patient_rank", "DM\npatient"),
             ("hypertension_global_rank", "HTN\nglobal"), ("hypertension_patient_rank", "HTN\npatient"),
             ("cvd_global_rank", "CVD\nglobal"), ("cvd_patient_rank", "CVD\npatient"), ("cvd_shares_tv", "CVD\nshares")]
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 3.9), sharex=True, sharey=True)
    for ax, run, title in ((axes[0], a, "A: overlapping subsamples (floor biased low)"),
                           (axes[1], b, "B: disjoint chunks (no shared rows)")):
        xs = range(len(names))
        w = 0.38
        ax.bar([x - w / 2 for x in xs], [run["metrics"][k]["within_mean"] for k, _ in names], w, color="0.65",
               label="same window (retraining noise)")
        ax.bar([x + w / 2 for x in xs], [run["metrics"][k]["cross_mean"] for k, _ in names], w, color="#1f5fa8",
               label="different windows")
        for x, (k, _) in zip(xs, names, strict=True):
            if run["metrics"][k]["p_value"] < 0.05:
                ax.text(x + w / 2, run["metrics"][k]["cross_mean"] + 0.012, "*", ha="center", fontsize=9)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.set_ylabel("distance", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[1].set_xticks(list(range(len(names))))
    axes[1].set_xticklabels([n for _, n in names], fontsize=6.5)
    axes[0].set_ylim(0, 0.5)  # headroom so the legend sits above every bar and asterisk (axes share y)
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "stability.pdf")
    fig.savefig(FIGS / "stability.png", dpi=300)
    plt.close(fig)


def fig_architecture() -> None:
    """Fig. 1: block diagram of the framework, plain black and white, top to bottom (fits the 6.3 in text width)."""
    from matplotlib.patches import Rectangle

    FIGS.mkdir(parents=True, exist_ok=True)
    n_inputs = len(CORE_FEATURES) + len(EXTENDED_FEATURES) + len(GLUCOSE_FEATURES) + len(BP_FEATURES)
    rc = {"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.3, 7.4))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 14.2)
        ax.axis("off")

        def box(x: float, y: float, w: float, h: float, title: str, body: str) -> None:
            ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=1.0))
            ax.text(x + w / 2, y + h / 2, f"$\\bf{{{title.replace(' ', '~')}}}$\n{body}", ha="center", va="center",
                    linespacing=1.3)

        def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": "black", "shrinkA": 0, "shrinkB": 0})

        def label(x: float, y: float, text: str, **kw: Any) -> None:
            ax.text(x, y, text, fontsize=8.5, ha="center", va="center", **kw)

        box(1.5, 12.7, 7.0, 1.3, "Step 1. Input record of an adult",
            f"{n_inputs} clinical, demographic, lifestyle and laboratory inputs,\nchecked against clinical ranges")
        box(0.2, 10.3, 4.5, 1.5, "Step 2. Diabetes model", "XGBoost + isotonic calibration\n(glucose and HbA1c left out)")
        box(5.3, 10.3, 4.5, 1.5, "Step 2. Hypertension model", "XGBoost + isotonic calibration\n(blood pressure left out)")
        box(1.5, 7.9, 7.0, 1.5, "Step 2. Cardiovascular disease model",
            "XGBoost + isotonic calibration\n(all inputs + $p_{DM}$ + $p_{HTN}$)")
        box(0.2, 5.3, 4.5, 1.7, "Step 3. Conformal prediction", "weighted cut-off values, 90% target\nanswer: 0, 1 or uncertain")
        box(5.3, 5.3, 4.5, 1.7, "Step 4. SHAP attribution", "risk split into a direct part and model\npathways through diabetes and hypertension")
        box(1.5, 3.4, 7.0, 1.1, "Step 5. Note writer", "turns the results into short claims")
        box(0.2, 1.15, 6.0, 1.75, "Step 5. Verifier",
            "keeps a claim only if it matches the model and the\nknowledge graph; blocks treatment orders; adds the\ndoctor sign-off line")
        box(6.8, 1.15, 3.0, 1.75, "Knowledge graph", "18 guideline notes")
        box(1.5, 0.0, 7.0, 0.85, "Web dashboard", "probabilities, explanations, uncertain answers and verified note")

        arrow(3.2, 12.7, 2.45, 11.8)          # inputs -> diabetes
        arrow(6.8, 12.7, 7.55, 11.8)          # inputs -> hypertension
        arrow(2.45, 10.3, 3.6, 9.4)           # diabetes -> CVD
        label(2.55, 9.75, "$p_{DM}$")
        arrow(7.55, 10.3, 6.4, 9.4)           # hypertension -> CVD
        label(7.45, 9.75, "$p_{HTN}$")
        ax.plot([5.0, 5.0], [12.7, 9.4], color="black", lw=1.0)          # raw inputs straight down to the CVD model
        ax.annotate("", xy=(5.0, 9.4), xytext=(5.0, 10.0),
                    arrowprops={"arrowstyle": "-|>", "lw": 1.0, "color": "black", "shrinkA": 0, "shrinkB": 0})
        ax.text(5.15, 12.25, "raw inputs", fontsize=8.5, ha="left", va="center")  # in the open space above the two models
        arrow(3.4, 7.9, 2.45, 7.0)            # CVD -> conformal
        arrow(6.6, 7.9, 7.55, 7.0)            # CVD -> SHAP
        label(5.0, 7.45, "$p_{DM}$, $p_{HTN}$, $p_{CVD}$")
        arrow(2.45, 5.3, 3.6, 4.5)            # conformal -> note writer
        arrow(7.55, 5.3, 6.4, 4.5)            # SHAP -> note writer
        arrow(3.2, 3.4, 3.2, 2.9)             # note writer -> verifier
        arrow(6.8, 2.02, 6.2, 2.02)           # knowledge graph -> verifier
        arrow(3.2, 1.15, 3.2, 0.85)           # verifier -> dashboard
        fig.tight_layout(pad=0.2)
        fig.savefig(FIGS / "architecture.png", dpi=300)
        plt.close(fig)


# ---------------------------------------------------------------- Table: input ablation
def table_ablation() -> None:
    arms = load("input_ablation.json")["arms"]
    base = next(iter(arms.values()))["macro_auroc"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Input set (strict mode) & Inputs & Diabetes & Hypert. & CVD & Macro AUROC (change) \\", r"\midrule"]
    for name, a in arms.items():
        delta = a["macro_auroc"] - base
        change = "" if a is next(iter(arms.values())) else f" ({sgn(delta)})".replace("-", "$-$")
        lines.append(f"{name} & {a['n_inputs']} & {f3(a['per_disease']['diabetes'])} & {f3(a['per_disease']['hypertension'])} & "
                     f"{f3(a['per_disease']['cvd'])} & {f3(a['macro_auroc'])}{change} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ablation.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Tables: conformal under shift, paired PICO comparison, input selection
def table_conformal_shift() -> None:
    origins = load("conformal_shift.json")["origins"]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Plain calibration} & \multicolumn{3}{c}{Re-weighted (used)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Test cycle & Diabetes & Hypert. & CVD & Diabetes & Hypert. & CVD \\", r"\midrule"]
    for cycle, o in origins.items():
        years = CYCLES[cycle].replace("-", "--")
        cells = [f3(o[kind]["coverage"][t]) for kind in ("plain", "weighted") for t in ("diabetes", "hypertension", "cvd")]
        lines.append(f"{years} ({cycle}) & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("conformal_shift.tex", "\n".join(lines) + "\n")


def table_paired() -> None:
    comp = load("paired_comparison.json")["comparators"]
    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Comparison model & Macro AUROC & Cascade minus model (95\% CI) \\", r"\midrule"]
    for c in comp.values():
        lo, hi = c["difference_ci95"]
        diff = f"{sgn(c['difference_cascade_minus_this'])} ({sgn(lo)}, {sgn(hi)})".replace("-", "$-$")
        lines.append(f"{c['label']} & {f3(c['macro_auroc'])} & {diff} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("paired.tex", "\n".join(lines) + "\n")


def table_selection() -> None:
    sets = load("input_selection_cv.json")["sets"]
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"Input set & Mean macro AUROC & Gain vs original & Cycles improved \\", r"\midrule"]
    for name, r in sets.items():
        gain = "" if name == "original inputs" else f"{sgn(r['mean_gain_vs_original'])}".replace("-", "$-$")
        done = "" if name == "original inputs" else f"{r['cycles_improved']} of {r['n_cycles']}"
        lines.append(f"{name.capitalize()} & {f3(r['mean_macro_auroc'])} & {gain} & {done} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("selection.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Table: subgroups
def table_subgroups() -> None:
    groups = load("model_card_strict.json")["subgroups"]
    lines = [r"\begin{tabular}{lrcc}", r"\toprule", r"Subgroup (test cycle) & $n$ & Macro AUROC & ECE \\", r"\midrule"]
    for g in groups:
        lines.append(f"{g['group'].replace('–', '--')} & {g['n']:,} & {f3(g['auroc'])} & {f3(g['ece'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("subgroups.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Further validation: untouched cycle, undiagnosed, coverage, deaths
def sgn4(x: float) -> str:
    """Signed 4-decimal number for small paired differences; a value that rounds to zero is shown without a sign."""
    t = f"{x:+.4f}"
    return "0.0000" if t in ("+0.0000", "-0.0000") else t


def pct0(x: float) -> str:
    return f"{100 * x:.0f}\\%"


def pct1(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def newest_run(prefix: str, needs: str) -> dict[str, Any]:
    """The newest complete run reports/<prefix>_<timestamp>.json whose `results` contain the key `needs`."""
    for path in sorted(R.glob(f"{prefix}_*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("quick_mode") and needs in data["results"]:
            return data
    raise FileNotFoundError(f"no complete reports/{prefix}_*.json with '{needs}'")


def newest(prefix: str, needs: str) -> dict[str, Any]:
    return newest_run(prefix, needs)["results"]


DISEASES = (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD"))
LC_PAIRS = (("LR", "cascade V1 minus logistic V1"), ("RF", "cascade V1 minus random forest V1"),
            ("XGB", "cascade V1 minus xgboost independent V1"), ("Inputs", "cascade V1 minus cascade ORIGINAL"))
NI_GROUPS = (("sleep hours", "Sleep"), ("physical activity and sitting", "Activity"), ("tobacco smoke exposure (serum cotinine)", "Cotinine"),
             ("blood lead and cadmium", "Metals"), ("inflammation (C-reactive protein)", "Crp"), ("mood (PHQ-9 depression score)", "Phq"),
             ("self-rated general health", "Health"), ("diet (one 24-hour recall)", "Diet"))
MO_OUTCOMES = (("", "death from any cause"), ("Cv", "death from heart disease or stroke"))
MO_MODELS = (("AgeSex", "age + sex"), ("Risks", "predicted risks only"), ("AgeSexRisks", "age + sex + predicted risks"),
             ("BmiSmoke", "age + sex + BMI + smoking"), ("All", "all 27 inputs (boosted Cox)"),
             ("AllRisks", "all 27 inputs + predicted risks (boosted Cox)"))
MO_DIFFS = (("Gain", "age + sex + predicted risks minus age + sex"),
            ("GainBmi", "age + sex + predicted risks minus age + sex + BMI + smoking"),
            ("BelowAll", "age + sex + predicted risks minus all 27 inputs (boosted Cox)"),
            ("AddToAll", "all 27 inputs + predicted risks (boosted Cox) minus all 27 inputs (boosted Cox)"))


EC_CYCLES = (("", "A-C"), ("A", "A"), ("B", "B"), ("C", "C"))          # macro tag, key in the report; "" = the three cycles pooled
EC_PAIRS = (("LR", "cascade V1 minus logistic V1"), ("RF", "cascade V1 minus random forest V1"),
            ("XGB", "cascade V1 minus xgboost independent V1"), ("Inputs", "cascade V1 minus cascade ORIGINAL"),
            ("VTwo", "cascade V1 minus cascade V2"), ("Full", "cascade FULL minus cascade V1"))


def earlier_numbers(put: Any) -> None:
    """Macros for the NHANES 1999-2004 test (cycles A-C), scored once under paper/PROTOCOL_EARLIER_CYCLES_1999_2004.md."""
    res = newest("earlier_cycles_ABC", "A-C")
    for tag, key in EC_CYCLES:
        c = res[key]
        p = f"Ec{tag}"
        put(f"{p}N", f"{c['n']:,}")
        macro = c["models"]["cascade V1"]["macro"]
        put(f"{p}Macro", f3(macro["auroc"]))
        put(f"{p}MacroLo", f3(macro["ci95"][0]))
        put(f"{p}MacroHi", f3(macro["ci95"][1]))
        for t, tn in DISEASES:
            put(f"{p}{tn}", f3(c["models"]["cascade V1"][t]["auroc"]))
        for name, pair in EC_PAIRS:
            d = c["paired"][pair]
            put(f"{p}Pair{name}", sgn4(d["difference"]))
            put(f"{p}Pair{name}Lo", sgn4(d["ci95"][0]))
            put(f"{p}Pair{name}Hi", sgn4(d["ci95"][1]))
    pooled = res["A-C"]
    put("EcJMacro", f3(res["J"]["models"]["cascade V1"]["macro"]["auroc"]))
    sub = pooled["complete_exam_subset"]
    put("EcCompShare", pct0(sub["share_of_adults"]))
    put("EcCompMacro", f3(sub["models"]["cascade V1"]["macro"]["auroc"]))
    w = pooled["survey_weighted"]["cascade V1 minus logistic V1"]
    put("EcWPair", sgn4(w["difference"]))
    put("EcWPairLo", sgn4(w["ci95"][0]))
    put("EcWPairHi", sgn4(w["ci95"][1]))
    for t, tn in DISEASES:
        put(f"EcEce{tn}", f3(pooled["calibration_cascade_V1"][t]["ece"]))
        for key, name in (("plain", "Plain"), ("reweighted_to_this_cycle", "Rew")):
            conf = pooled["conformal_cascade_V1"][key]
            put(f"EcCov{name}{tn}", f3(conf["coverage_per_label"][t]))
            put(f"EcUnc{name}{tn}", pct0(conf["uncertain_rate"][t]))


def table_earlier() -> None:
    res = newest("earlier_cycles_ABC", "A-C")
    cyc = [res[k] for k in ("A", "B", "C", "A-C")]

    def cell(a: float, lo: float, hi: float, signed: bool = False) -> str:
        fmt = sgn4 if signed else f3
        return f"{fmt(a)} ({fmt(lo)}, {fmt(hi)})".replace("-", "$-$")

    def pair_row(label: str, key: str) -> str:
        return f"{label} & " + " & ".join(cell(c["paired"][key]["difference"], *c["paired"][key]["ci95"], signed=True) for c in cyc) + r" \\"

    def disease_row(label: str, t: str) -> str:
        return f"{label} & " + " & ".join(f3(c["models"]["cascade V1"][t]["auroc"]) for c in cyc) + r" \\"

    def coverage(c: dict[str, Any]) -> str:
        cov = c["conformal_cascade_V1"]["reweighted_to_this_cycle"]["coverage_per_label"]
        return " / ".join(f3(cov[t]) for t, _ in DISEASES)

    macro_cells = [cell(c["models"]["cascade V1"]["macro"]["auroc"], *c["models"]["cascade V1"]["macro"]["ci95"]) for c in cyc]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Cascade (24 inputs, trained on 2005--2016) & 1999--2000 (A) & 2001--2002 (B) & 2003--2004 (C) & A--C pooled \\", r"\midrule",
             "Adults scored & " + " & ".join(f"{c['n']:,}" for c in cyc) + r" \\",
             "Macro AUROC & " + " & ".join(macro_cells) + r" \\",
             disease_row("Diabetes", "diabetes"), disease_row("Hypertension", "hypertension"), disease_row("CVD", "cvd"),
             pair_row("Cascade minus logistic regression", "cascade V1 minus logistic V1"),
             pair_row("Cascade minus random forest", "cascade V1 minus random forest V1"),
             pair_row("Cascade minus independent XGBoost", "cascade V1 minus xgboost independent V1"),
             pair_row("24 inputs minus the original 11", "cascade V1 minus cascade ORIGINAL"),
             pair_row("24 inputs minus 22 (without HDL, creatinine)", "cascade V1 minus cascade V2"),
             "Survey-weighted: cascade minus logistic regression & " + " & ".join(
                 cell(c["survey_weighted"]["cascade V1 minus logistic V1"]["difference"], *c["survey_weighted"]["cascade V1 minus logistic V1"]["ci95"],
                      signed=True) for c in cyc) + r" \\",
             "Conformal coverage after re-weighting (diabetes / hypertension / CVD) & " + " & ".join(coverage(c) for c in cyc) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    write("earlier.tex", "\n".join(lines) + "\n")


KN_CYCLES = (("", "K-pooled"), ("Ya", "K2019"), ("Yb", "K2020"), ("Yc", "K2021"), ("Yd", "K2024"))   # macro tag, key in the report
KN_PAIRS = (("LR", "cascade minus logistic"), ("RF", "cascade minus random forest"), ("XGB", "cascade minus xgboost independent"),
            ("Simple", "cascade minus logistic age+sex+BMI"))


def knhanes_numbers(put: Any) -> None:
    """Macros for the KNHANES (Korea) test of the reduced 17-input model, scored once under paper/PROTOCOL_KNHANES_2019_2024.md."""
    run = newest_run("knhanes_K", "K-pooled")
    res = run["results"]
    put("KnReduced", str(len(run["reduced_inputs"])))
    put("KnBoot", f"{run['bootstrap_resamples']:,}")
    for tag, key in KN_CYCLES:
        c = res[key]
        p = f"Kn{tag}"
        put(f"{p}N", f"{c['n']:,}")
        macro = c["models"]["cascade"]["macro"]
        put(f"{p}Macro", f3(macro["auroc"]))
        put(f"{p}MacroLo", f3(macro["ci95"][0]))
        put(f"{p}MacroHi", f3(macro["ci95"][1]))
        for t, tn in DISEASES:
            put(f"{p}{tn}", f3(c["models"]["cascade"][t]["auroc"]))
            put(f"{p}CovRew{tn}", f3(c["conformal"]["reweighted_to_this_data"]["coverage_per_label"][t]))
        for name, pair in KN_PAIRS:
            d = c["paired"][pair]
            put(f"{p}Pair{name}", sgn4(d["difference"]))
            put(f"{p}Pair{name}Lo", sgn4(d["ci95"][0]))
            put(f"{p}Pair{name}Hi", sgn4(d["ci95"][1]))
    pooled, ref = res["K-pooled"], res["J"]
    put("KnJMacro", f3(ref["models"]["cascade"]["macro"]["auroc"]))
    put("KnLogitMacro", f3(pooled["models"]["logistic"]["macro"]["auroc"]))
    put("KnSimpleMacro", f3(pooled["models"]["logistic age+sex+BMI"]["macro"]["auroc"]))
    w = pooled["survey_weighted"]
    put("KnWMacro", f3(w["cascade"]["weighted_macro_auroc"]))
    put("KnWPair", sgn4(w["cascade minus logistic"]["difference"]))
    put("KnWPairLo", sgn4(w["cascade minus logistic"]["ci95"][0]))
    put("KnWPairHi", sgn4(w["cascade minus logistic"]["ci95"][1]))
    for t, tn in DISEASES:
        put(f"KnPrev{tn}", pct1(pooled["prevalence"][t]["unweighted"]))
        put(f"KnJPrev{tn}", pct1(ref["prevalence"][t]["unweighted"]))
        cal = pooled["calibration_cascade"][t]
        put(f"KnPred{tn}", f3(cal["mean_predicted"]))
        put(f"KnObs{tn}", f3(cal["observed"]))
        put(f"KnEce{tn}", f3(cal["ece"]))
        for key, name in (("plain", "Plain"), ("reweighted_to_this_data", "Rew")):
            conf = pooled["conformal"][key]
            put(f"KnCov{name}{tn}", f3(conf["coverage_per_label"][t]))
            put(f"KnUnc{name}{tn}", pct0(conf["uncertain_rate"][t]))
        put(f"KnSimple{tn}", f3(pooled["models"]["logistic age+sex+BMI"][t]["auroc"]))


def table_knhanes() -> None:
    res = newest("knhanes_K", "K-pooled")
    cyc = [res[k] for k in ("K2019", "K2020", "K2021", "K2024", "K-pooled")]

    def cell(a: float, lo: float, hi: float, signed: bool = False) -> str:
        fmt = sgn4 if signed else f3
        return f"{fmt(a)} ({fmt(lo)}, {fmt(hi)})".replace("-", "$-$")

    def pair_row(label: str, key: str) -> str:
        return f"{label} & " + " & ".join(cell(c["paired"][key]["difference"], *c["paired"][key]["ci95"], signed=True) for c in cyc) + r" \\"

    def disease_row(label: str, t: str) -> str:
        return f"{label} & " + " & ".join(f3(c["models"]["cascade"][t]["auroc"]) for c in cyc) + r" \\"

    def coverage(c: dict[str, Any]) -> str:
        cov = c["conformal"]["reweighted_to_this_data"]["coverage_per_label"]
        return " / ".join(f3(cov[t]) for t, _ in DISEASES)

    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Reduced cascade (17 inputs, trained on NHANES 2005--2016) & KNHANES 2019 & 2020 & 2021 & 2024 & Pooled \\", r"\midrule",
             "Adults scored & " + " & ".join(f"{c['n']:,}" for c in cyc) + r" \\",
             "Macro AUROC & " + " & ".join(cell(c["models"]["cascade"]["macro"]["auroc"], *c["models"]["cascade"]["macro"]["ci95"]) for c in cyc) + r" \\",
             disease_row("Diabetes", "diabetes"), disease_row("Hypertension", "hypertension"), disease_row("CVD", "cvd"),
             pair_row("Cascade minus logistic regression", "cascade minus logistic"),
             pair_row("Cascade minus random forest", "cascade minus random forest"),
             pair_row("Cascade minus independent XGBoost", "cascade minus xgboost independent"),
             pair_row("Cascade minus age + sex + BMI regression", "cascade minus logistic age+sex+BMI"),
             "Survey-weighted: cascade minus logistic regression & " + " & ".join(
                 cell(c["survey_weighted"]["cascade minus logistic"]["difference"], *c["survey_weighted"]["cascade minus logistic"]["ci95"],
                      signed=True) for c in cyc) + r" \\",
             "Conformal coverage after re-weighting (diabetes / hypertension / CVD) & " + " & ".join(coverage(c) for c in cyc) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    write("knhanes.tex", "\n".join(lines) + "\n")


NB_THRESHOLDS = (("0.10", "Ten"), ("0.20", "Twenty"), ("0.30", "Thirty"))
NB_SHARES = (("0.10", "Ten"), ("0.20", "Twenty"), ("0.30", "Thirty"), ("0.40", "Forty"))
NB_KEYS = (("Simple", "age + sex + BMI"), ("Logit", "logistic, all inputs"), ("Xgb", "XGBoost, all inputs"))
SCREEN_KEY = "adults who do not already know they have the disease"


def per100(x: float) -> str:
    return f"{100 * x:.1f}"


def sgn1(x: float) -> str:
    """Signed one-decimal number for a difference expressed per 100 adults or in percentage points."""
    t = f"{100 * x:+.1f}"
    return "0.0" if t in ("+0.0", "-0.0") else t


def net_benefit_numbers(put: Any) -> None:
    """Macros for the decision-curve and screening-rank analysis (training cycles 2005-2016 only)."""
    run = newest_run("net_benefit", "all adults")
    nb, sc = run["results"]["all adults"], run["results"][SCREEN_KEY]
    put("NbBoot", f"{run['bootstrap_resamples']:,}")
    for t, tn in DISEASES:
        put(f"NbPrev{tn}", pct1(nb[t]["prevalence"]))
        for thr, tag in NB_THRESHOLDS:
            e = nb[t]["thresholds"][thr]
            put(f"Nb{tag}{tn}All", per100(e["treat_all"]))
            for name, key in NB_KEYS:
                put(f"Nb{tag}{tn}{name}", per100(e[key]["net_benefit"]))
            d = e["xgboost_minus"]["age + sex + BMI"]
            put(f"Nb{tag}{tn}Diff", sgn1(d["difference"]))
            put(f"Nb{tag}{tn}DiffLo", sgn1(d["ci95"][0]))
            put(f"Nb{tag}{tn}DiffHi", sgn1(d["ci95"][1]))
    for t, tn in DISEASES[:2]:
        put(f"NcCases{tn}", f"{sc[t]['cases']:,}")
        put(f"NcN{tn}", f"{sc[t]['n']:,}")
        put(f"NcPrev{tn}", pct1(sc[t]["prevalence"]))
        for thr, tag in NB_SHARES:
            e = sc[t]["top_share"][thr]
            for name, key in NB_KEYS:
                put(f"Nc{tag}{tn}{name}", pct1(e[key]["sensitivity"]))
                put(f"Nc{tag}{tn}PerCase{name}", f"{e[key]['adults_flagged_per_case_found']:.1f}")
            d = e["xgboost_minus"]["age + sex + BMI"]
            put(f"Nc{tag}{tn}Diff", sgn1(d["difference"]))
            put(f"Nc{tag}{tn}DiffLo", sgn1(d["ci95"][0]))
            put(f"Nc{tag}{tn}DiffHi", sgn1(d["ci95"][1]))


def table_net_benefit() -> None:
    nb = newest("net_benefit", "all adults")["all adults"]

    def cell(x: float) -> str:
        return per100(x).replace("-", "$-$")

    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             (r"Disease (prevalence) & Threshold & Flag everybody & Age + sex + BMI & Logistic, all inputs & XGBoost, all inputs & "
              r"XGBoost minus age + sex + BMI (95\% CI) \\"), r"\midrule"]
    for i, (t, name) in enumerate((("diabetes", "Diabetes"), ("hypertension", "Hypertension"), ("cvd", "CVD"))):
        if i:
            lines.append(r"\midrule")
        for j, (thr, _) in enumerate(NB_THRESHOLDS):
            e = nb[t]["thresholds"][thr]
            d = e["xgboost_minus"]["age + sex + BMI"]
            label = f"{name} ({100 * nb[t]['prevalence']:.1f}\\%)" if j == 0 else ""
            diff = f"{sgn1(d['difference'])} ({sgn1(d['ci95'][0])}, {sgn1(d['ci95'][1])})".replace("-", "$-$")
            lines.append(f"{label} & {round(100 * float(thr))}\\% & {cell(e['treat_all'])} & " + " & ".join(cell(e[k]["net_benefit"]) for _, k in NB_KEYS)
                         + f" & {diff} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("net_benefit.tex", "\n".join(lines) + "\n")


def table_screening_rank() -> None:
    sc = newest("net_benefit", "all adults")[SCREEN_KEY]
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             (r"Disease (undiagnosed cases) & Flag the top & Chance & Age + sex + BMI & Logistic, all inputs & XGBoost, all inputs & "
              r"XGBoost minus age + sex + BMI (points, 95\% CI) \\"), r"\midrule"]
    for i, (t, name) in enumerate((("diabetes", "Diabetes"), ("hypertension", "Hypertension"))):
        if i:
            lines.append(r"\midrule")
        for j, (thr, _) in enumerate(NB_SHARES):
            e = sc[t]["top_share"][thr]
            d = e["xgboost_minus"]["age + sex + BMI"]
            label = f"{name} ({sc[t]['cases']:,})" if j == 0 else ""
            chance = f"{100 * float(thr):.1f} ({1 / sc[t]['prevalence']:.1f})"
            cells = " & ".join(f"{100 * e[k]['sensitivity']:.1f} ({e[k]['adults_flagged_per_case_found']:.1f})" for _, k in NB_KEYS)
            diff = f"{sgn1(d['difference'])} ({sgn1(d['ci95'][0])}, {sgn1(d['ci95'][1])})"
            lines.append(f"{label} & {round(100 * float(thr))}\\% & {chance} & {cells} & {diff} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("screening_rank.tex", "\n".join(lines) + "\n")


def validation_numbers(put: Any) -> None:
    """Macros for the four further validation analyses (cycle 2021-23, undiagnosed adults, subgroup coverage, linked deaths)."""
    res = newest("untouched_cycle_L", "L")
    cycles = (("Lc", res["L"]), ("LcJ", res["J"]))
    for prefix, c in cycles:
        put(f"{prefix}N", f"{c['n']:,}")
        macro = c["models"]["cascade V1"]["macro"]
        put(f"{prefix}Macro", f3(macro["auroc"]))
        put(f"{prefix}MacroLo", f3(macro["ci95"][0]))
        put(f"{prefix}MacroHi", f3(macro["ci95"][1]))
        for t, tn in DISEASES:
            put(f"{prefix}{tn}", f3(c["models"]["cascade V1"][t]["auroc"]))
        for name, key in LC_PAIRS:
            p = c["paired"][key]
            put(f"{prefix}Pair{name}", sgn4(p["difference"]))
            put(f"{prefix}Pair{name}Lo", sgn4(p["ci95"][0]))
            put(f"{prefix}Pair{name}Hi", sgn4(p["ci95"][1]))
        sub = c["complete_exam_subset"]
        put(f"{prefix}CompN", f"{sub['n']:,}")
        put(f"{prefix}CompShare", pct0(sub["share_of_adults"]))
        put(f"{prefix}CompMacro", f3(sub["models"]["cascade V1"]["macro"]["auroc"]))
        w = c["survey_weighted"]["cascade V1 minus logistic V1"]
        put(f"{prefix}WPair", sgn4(w["difference"]))
        put(f"{prefix}WPairLo", sgn4(w["ci95"][0]))
        put(f"{prefix}WPairHi", sgn4(w["ci95"][1]))
    L = res["L"]
    for t, tn in DISEASES:
        put(f"LcEce{tn}", f3(L["calibration_cascade_V1"][t]["ece"]))
        for key, name in (("plain", "Plain"), ("reweighted_to_this_cycle", "Rew")):
            conf = L["conformal_cascade_V1"][key]
            put(f"LcCov{name}{tn}", f3(conf["coverage_per_label"][t]))
            put(f"LcUnc{name}{tn}", pct0(conf["uncertain_rate"][t]))
    put("LcWeightedMacro", f3(L["survey_weighted"]["cascade V1"]["weighted_macro_auroc"]))

    scr = newest("screening_reliability", "older_only_decision")
    for t, tn in DISEASES[:2]:
        u = scr["undiagnosed"][t]
        put(f"ScCases{tn}", f"{u['cases']:,}")
        put(f"ScShare{tn}", pct0(u["undiagnosed_share_of_cases"]))
        for who, key in (("Undx", "undiagnosed"), ("Dx", "already diagnosed")):
            v = u[key]
            put(f"Sc{who}N{tn}", f"{v['n_cases']:,}")
            put(f"Sc{who}Auc{tn}", f3(v["auroc_vs_healthy"]))
            put(f"Sc{who}AucLo{tn}", f3(v["ci95"][0]))
            put(f"Sc{who}AucHi{tn}", f3(v["ci95"][1]))
            put(f"Sc{who}Catch{tn}", pct0(v["caught_when_flagging_top_20pct"]))
        put(f"ScFlagged{tn}", pct1(u["undiagnosed"]["share_of_flagged_adults"]))
    put("ScFlagShare", pct0(next(iter(scr["undiagnosed"].values()))["flagged_share"]))
    ac = scr["age_calibration"]
    for t, tn in DISEASES:
        for group, key in (("age: 60+", "Old"), ("age: 20-39", "Young")):
            put(f"ScCov{key}{tn}", f3(ac[group][t]["shipped (re-weighted)"]["coverage"]))
        put(f"ScBandOld{tn}", f3(ac["age: 60+"][t]["age-band calibration"]["coverage"]))
        put(f"ScUncShip{tn}", pct0(ac["all adults"][t]["shipped (re-weighted)"]["uncertain"]))
        put(f"ScUncBand{tn}", pct0(ac["all adults"][t]["age-band calibration"]["uncertain"]))
        put(f"ScUncUnion{tn}", pct0(ac["all adults"][t]["safe union"]["uncertain"]))
        put(f"ScUncYoungShip{tn}", pct0(ac["age: 20-39"][t]["shipped (re-weighted)"]["uncertain"]))
        put(f"ScUncYoungBand{tn}", pct0(ac["age: 20-39"][t]["age-band calibration"]["uncertain"]))
        buckets = scr["abstention"][t]["buckets"]
        put(f"ScPrev{tn}", pct1(scr["abstention"][t]["overall_prevalence"]))
        put(f"ScIllNo{tn}", pct1(buckets["confident no"]["disease_rate"]))
        put(f"ScIllUnc{tn}", pct1(buckets["uncertain"]["disease_rate"]))
        put(f"ScIllYes{tn}", pct1(buckets["confident yes"]["disease_rate"]))
        put(f"ScShareUnc{tn}", pct0(buckets["uncertain"]["share"]))
    for t, tn in DISEASES:
        d = scr["older_only_decision"][t]
        put(f"ScRuleCov{tn}", f3(d["coverage_older_rule"]))
        put(f"ScShipUncOld{tn}", pct1(d["uncertain_older_shipped"]))
        put(f"ScRuleUncOld{tn}", pct1(d["uncertain_older_rule"]))
        put(f"ScRuleExtra{tn}", f"{100 * d['extra_uncertain_all_adults']:.1f}")
        put(f"ScRulePass{tn}", "passed" if d["adopt"] else "did not pass")
    black = ac["ethnicity: Non-Hispanic Black"]["diabetes"]
    put("ScCovBlackDM", f3(black["shipped (re-weighted)"]["coverage"]))
    put("ScRuleCovBlackDM", f3(black["age 60+ only"]["coverage"]))
    put("ScRuleCovBmiDM", f3(ac["BMI: 30+"]["diabetes"]["age 60+ only"]["coverage"]))
    put("ScCovBmiDM", f3(ac["BMI: 30+"]["diabetes"]["shipped (re-weighted)"]["coverage"]))

    ni_run = newest_run("new_inputs", "groups")
    ni = ni_run["results"]
    put("NiGroups", str(len(ni["groups"])))
    put("NiBoot", f"{ni_run['bootstrap_resamples']:,}")
    for key, name in NI_GROUPS:
        m = ni["groups"][key]["compare"]["macro"]
        put(f"Ni{name}", sgn4(m["difference"]))
        put(f"Ni{name}Lo", sgn4(m["ci95"][0]))
        put(f"Ni{name}Hi", sgn4(m["ci95"][1]))
    health = ni["groups"]["self-rated general health"]
    for t, tn in DISEASES:
        put(f"NiHealth{tn}", sgn4(health["compare"]["per_head"][t]["difference"]))
    for t, tn in DISEASES[:2]:
        for who, key in (("Undx", "undiagnosed"), ("Dx", "already diagnosed")):
            v = health["by_awareness"][t][key]
            put(f"NiHealth{who}{tn}", sgn4(v["difference"]))
            put(f"NiHealth{who}Lo{tn}", sgn4(v["ci95"][0]))
            put(f"NiHealth{who}Hi{tn}", sgn4(v["ci95"][1]))
    everything = ni["all_together"]["compare"]["macro"]
    put("NiAll", sgn4(everything["difference"]))
    put("NiAllLo", sgn4(everything["ci95"][0]))
    put("NiAllHi", sgn4(everything["ci95"][1]))
    put("NiOtherMax", sgn4(max(g["compare"]["macro"]["difference"] for k, g in ni["groups"].items() if k != "self-rated general health")))
    put("ScBandBmiDM", f3(ac["BMI: 30+"]["diabetes"]["age-band calibration"]["coverage"]))
    earlier_numbers(put)
    net_benefit_numbers(put)
    knhanes_numbers(put)

    mort_run = newest_run("mortality_validation", "outcomes")
    put("MoBoot", f"{mort_run['bootstrap_resamples']:,}")
    mort = mort_run["results"]
    cohort = mort["cohort"]
    put("MoN", f"{cohort['adults']:,}")
    put("MoDeaths", f"{cohort['deaths_all']:,}")
    put("MoCvdDeaths", f"{cohort['deaths_cvd']:,}")
    put("MoFollow", f"{cohort['median_followup_years']:.1f}")
    for tag, outcome in MO_OUTCOMES:
        o = mort["outcomes"][outcome]
        for name, key in MO_MODELS:
            put(f"Mo{tag}{name}", f3(o["models"][key]["c_index"]))
            put(f"Mo{tag}{name}Lo", f3(o["models"][key]["ci95"][0]))
            put(f"Mo{tag}{name}Hi", f3(o["models"][key]["ci95"][1]))
        for name, key in MO_DIFFS:
            d = o["differences"][key]
            put(f"Mo{tag}{name}", sgn4(d["difference"]))
            put(f"Mo{tag}{name}Lo", sgn4(d["ci95"][0]))
            put(f"Mo{tag}{name}Hi", sgn4(d["ci95"][1]))
        g = o["gradient_within_5y_age_bands"]
        put(f"Mo{tag}Ratio", f"{g['rate_ratio_top_vs_bottom']['value']:.2f}")
        put(f"Mo{tag}RatioLo", f"{g['rate_ratio_top_vs_bottom']['ci95'][0]:.2f}")
        put(f"Mo{tag}RatioHi", f"{g['rate_ratio_top_vs_bottom']['ci95'][1]:.2f}")
        put(f"Mo{tag}RateLow", f"{g['bottom third']['rate_per_1000_py']:.1f}")
        put(f"Mo{tag}RateHigh", f"{g['top third']['rate_per_1000_py']:.1f}")
        for t, tn in DISEASES:
            put(f"Mo{tag}HR{tn}", f"{o['hazard_ratios_per_sd_each_risk_alone'][f'risk_{t}']['hazard_ratio']:.2f}")
            put(f"Mo{tag}HRJoint{tn}", f"{o['hazard_ratios_per_sd'][f'risk_{t}']['hazard_ratio']:.2f}")


def table_new_inputs() -> None:
    ni = newest("new_inputs", "groups")
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Group added to the 27 inputs & How it is collected & Macro AUROC gain (95\% CI) & Cycles better / recorded & Passed the rule \\", r"\midrule"]
    for key, _ in NI_GROUPS:
        g = ni["groups"][key]
        m, d = g["compare"]["macro"], g["decision"]
        gain = f"{sgn4(m['difference'])} ({sgn4(m['ci95'][0])}, {sgn4(m['ci95'][1])})".replace("-", "$-$")
        lines.append(f"{key[0].upper() + key[1:]} & {g['how_collected']} & {gain} & {len(d['cycles_better'])} / {len(d['eligible_cycles'])} & "
                     f"{'Yes' if d['adopt'] else 'No'} \\\\")
    allm = ni["all_together"]["compare"]["macro"]
    lines += [r"\midrule", f"All eight together & & {sgn4(allm['difference'])} ({sgn4(allm['ci95'][0])}, {sgn4(allm['ci95'][1])}) & & \\\\",
              r"\bottomrule", r"\end{tabular}"]
    write("new_inputs.tex", "\n".join(lines) + "\n")


def table_untouched() -> None:
    res = newest("untouched_cycle_L", "L")
    cyc = (res["J"], res["L"])

    def cell(a: float, lo: float, hi: float, signed: bool = False) -> str:
        fmt = sgn4 if signed else f3
        return f"{fmt(a)} ({fmt(lo)}, {fmt(hi)})".replace("-", "$-$")

    def model_row(label: str, path: tuple[str, ...]) -> str:
        cells = []
        for c in cyc:
            m = c["models"]["cascade V1"]
            for k in path:
                m = m[k]
            cells.append(cell(m["auroc"], m["ci95"][0], m["ci95"][1]))
        return f"{label} & " + " & ".join(cells) + r" \\"

    def pair_row(label: str, key: str) -> str:
        return f"{label} & " + " & ".join(cell(c["paired"][key]["difference"], *c["paired"][key]["ci95"], signed=True) for c in cyc) + r" \\"

    lines = [r"\begin{tabular}{lcc}", r"\toprule", r"Cascade (24 inputs, trained on 2005--2016) & 2017--2018 (J) & 2021--2023 (L) \\", r"\midrule",
             "Adults scored & " + " & ".join(f"{c['n']:,}" for c in cyc) + r" \\",
             model_row("Macro AUROC", ("macro",)), model_row("Diabetes", ("diabetes",)),
             model_row("Hypertension", ("hypertension",)), model_row("CVD", ("cvd",)),
             pair_row("Cascade minus logistic regression", "cascade V1 minus logistic V1"),
             pair_row("Cascade minus random forest", "cascade V1 minus random forest V1"),
             pair_row("Cascade minus independent XGBoost", "cascade V1 minus xgboost independent V1"),
             pair_row("24 inputs minus the original 11", "cascade V1 minus cascade ORIGINAL"),
             "Survey-weighted: cascade minus logistic regression & " + " & ".join(
                 cell(c["survey_weighted"]["cascade V1 minus logistic V1"]["difference"], *c["survey_weighted"]["cascade V1 minus logistic V1"]["ci95"],
                      signed=True) for c in cyc) + r" \\",
             "Macro AUROC, adults with all three exam measures & " + " & ".join(
                 cell(c["complete_exam_subset"]["models"]["cascade V1"]["macro"]["auroc"],
                      *c["complete_exam_subset"]["models"]["cascade V1"]["macro"]["ci95"]) for c in cyc) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    write("untouched.tex", "\n".join(lines) + "\n")


def table_undiagnosed() -> None:
    u = newest("screening_reliability", "older_only_decision")["undiagnosed"]
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Disease & Cases & Number & AUROC against healthy adults (95\% CI) & Cases found in the top 20\% of scores \\", r"\midrule"]
    for t, name in (("diabetes", "Diabetes"), ("hypertension", "Hypertension")):
        for key, label in (("already diagnosed", "Already diagnosed"), ("undiagnosed", "Undiagnosed")):
            v = u[t][key]
            lines.append(f"{name} & {label} & {v['n_cases']:,} & {f3(v['auroc_vs_healthy'])} ({f3(v['ci95'][0])}, {f3(v['ci95'][1])}) & "
                         f"{pct0(v['caught_when_flagging_top_20pct'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("undiagnosed.tex", "\n".join(lines) + "\n")


def table_age_coverage() -> None:
    ac = newest("screening_reliability", "older_only_decision")["age_calibration"]
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Shipped (re-weighted) sets} & \multicolumn{2}{c}{One set per age band} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Disease & Age & Coverage & Uncertain & Coverage & Uncertain \\", r"\midrule"]
    for t, name in (("diabetes", "Diabetes"), ("hypertension", "Hypertension"), ("cvd", "CVD")):
        for band in ("20-39", "40-59", "60+", None):
            row = ac["all adults" if band is None else f"age: {band}"][t]
            s, b = row["shipped (re-weighted)"], row["age-band calibration"]
            label = "All adults" if band is None else band.replace("-", "--")
            lines.append(f"{name if band == '20-39' else ''} & {label} & {f3(s['coverage'])} & {pct0(s['uncertain'])} & "
                         f"{f3(b['coverage'])} & {pct0(b['uncertain'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("age_coverage.tex", "\n".join(lines) + "\n")


def table_mortality() -> None:
    o = newest("mortality_validation", "outcomes")["outcomes"]
    any_, cvd = (o[k] for k in ("death from any cause", "death from heart disease or stroke"))

    def ci_cell(m: dict[str, Any]) -> str:
        return f"{f3(m['c_index'])} ({f3(m['ci95'][0])}, {f3(m['ci95'][1])})"

    lines = [r"\begin{tabular}{lcc}", r"\toprule",
             r"Inputs to the survival model & Death from any cause & Death from heart disease or stroke \\", r"\midrule"]
    for label, key in (("Age and sex", "age + sex"), ("Age, sex, BMI and smoking", "age + sex + BMI + smoking"),
                       ("The three predicted risks only", "predicted risks only"),
                       ("Age, sex and the three predicted risks", "age + sex + predicted risks"),
                       ("All 27 inputs (boosted survival model)", "all 27 inputs (boosted Cox)"),
                       ("All 27 inputs and the three predicted risks", "all 27 inputs + predicted risks (boosted Cox)")):
        lines.append(f"{label} & {ci_cell(any_['models'][key])} & {ci_cell(cvd['models'][key])} \\\\")
    lines.append(r"\midrule")
    for label, key in (("Gain from adding the risks to age and sex", MO_DIFFS[0][1]),
                       ("Gain from adding the risks to all 27 inputs", MO_DIFFS[3][1])):
        cells = [f"{sgn4(o_[ 'differences'][key]['difference'])} ({sgn4(o_['differences'][key]['ci95'][0])}, "
                 f"{sgn4(o_['differences'][key]['ci95'][1])})".replace("-", "$-$") for o_ in (any_, cvd)]
        lines.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("mortality.tex", "\n".join(lines) + "\n")


# ---------------------------------------------------------------- Neural models and clinical risk scores (Colab run)
BS_MODELS = (("logistic_regression", "Lr", "Logistic regression"), ("random_forest", "Rf", "Random forest"),
             ("lightgbm", "Lgbm", "LightGBM"), ("catboost", "Cb", "CatBoost"),
             ("xgboost_independent", "Xgb", "XGBoost, independent heads"), ("xgboost_cascade", "Casc", "XGBoost cascade (this work)"),
             ("mlp", "Mlp", "MLP 128-64-32"), ("realmlp", "Real", "RealMLP"), ("tabnet", "Tab", "TabNet"),
             ("tabtransformer", "Tt", "TabTransformer"), ("age_sex_bmi", "Simple", "Logistic regression, age + sex + BMI only"))
RS_SCORES = (("pce", "Pce"), ("framingham", "Fr"))


def baselines_run() -> dict[str, Any]:
    """The newest complete reports/baselines_positioning_<stamp>.json: a full run of scripts/colab_baselines_and_positioning.py,
    never a --quick one, with every model scored (a NOT RUN row would leave a hole in the table)."""
    for path in sorted(R.glob("baselines_positioning_*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("quick_mode") and all(m.get("status") == "ok" for m in data["models"].values()) \
                and all(sc.get("status") == "ok" for sc in data["clinical_scores"].values()):
            return data
    raise FileNotFoundError("no complete (not quick, nothing NOT RUN) reports/baselines_positioning_*.json")


def ci_cell(a: float, lo: float, hi: float, signed: bool = False) -> str:
    fmt = sgn4 if signed else f3
    return f"{fmt(a)} ({fmt(lo)}, {fmt(hi)})".replace("-", "$-$")


def table_baselines() -> None:
    run = baselines_run()
    models = run["models"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Model & Diabetes & Hypertension & CVD & Macro AUROC (95\% CI) & Cascade minus model (95\% CI) \\", r"\midrule"]
    for key, _, label in BS_MODELS:
        m = models[key]
        diff = ("--" if key == "xgboost_cascade"
                else ci_cell(m["cascade_minus_this"]["difference"], *m["cascade_minus_this"]["ci95"], signed=True))
        lines.append(f"{label} & " + " & ".join(f3(m["per_label"][t]["auroc"]) for t, _ in DISEASES)
                     + f" & {ci_cell(m['macro_auroc'], *m['macro_auroc_ci95'])} & {diff} " + r"\\")
        if key in ("xgboost_independent", "xgboost_cascade", "tabtransformer"):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("baselines.tex", "\n".join(lines) + "\n")


def table_risk_scores() -> None:
    run = baselines_run()
    sc = run["clinical_scores"]
    cols = [sc[k] for k, _ in RS_SCORES]

    def row(label: str, f: Any) -> str:
        return f"{label} & " + " & ".join(f(c) for c in cols) + r" \\"

    lines = [r"\begin{tabular}{lcc}", r"\toprule",
             r"CVD, 2017--2018 test adults & Pooled Cohort Equations (2013) & Framingham general CVD (2008) \\", r"\midrule",
             row("Ages scored", lambda c: f"{c['age_range'][0]}--{c['age_range'][1]}"),
             row("Adults scored (share of the test adults)", lambda c: f"{c['n_rows']:,} ({pct0(c['share_of_test'])})"),
             row("CVD prevalence in those adults", lambda c: pct1(c["cvd_prevalence"])),
             row("AUROC of the risk score (95\\% CI)", lambda c: ci_cell(c["auroc"]["score"], *c["auroc_ci95"]["score"])),
             row("AUROC of the cascade, same adults", lambda c: ci_cell(c["auroc"]["xgboost_cascade"], *c["auroc_ci95"]["xgboost_cascade"])),
             row("AUROC of logistic regression, same adults", lambda c: ci_cell(c["auroc"]["logistic_regression"], *c["auroc_ci95"]["logistic_regression"])),
             row("AUROC of age + sex + BMI regression, same adults", lambda c: ci_cell(c["auroc"]["age_sex_bmi"], *c["auroc_ci95"]["age_sex_bmi"])),
             row("Cascade minus risk score, paired (95\\% CI)",
                 lambda c: ci_cell(c["cascade_minus_score"]["difference"], *c["cascade_minus_score"]["ci95"], signed=True)),
             r"\bottomrule", r"\end{tabular}"]
    write("risk_scores.tex", "\n".join(lines) + "\n")


MI_STEPS = (("S0", "Full", "None: every input given"), ("S1", "NoAcr", "Urine albumin/creatinine ratio"),
            ("S2", "NoCbc", "+ blood count (4 inputs)"), ("S3", "NoChem", "+ blood chemistry (7 inputs)"),
            ("S4", "NoFam", "+ family history and pulse (3 inputs)"),
            ("S5", "NoLab", "+ glucose, HbA1c, cholesterol and triglycerides (6 inputs)"),
            ("S6", "NoBp", "+ blood pressure (2 inputs)"),
            ("S7", "Base", "+ smoking, ethnicity, education, income, activity (5 inputs): only age, sex and BMI left"))


def missing_run() -> dict[str, Any]:
    """The newest complete reports/missing_inputs_<stamp>.json (never --quick) holding all eight scenarios."""
    for path in sorted(R.glob("missing_inputs_*.json"), reverse=True):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("quick_mode") and len(data["results"].get("scenarios", [])) == len(MI_STEPS):
            return data
    raise FileNotFoundError("no complete (not quick) reports/missing_inputs_*.json with all eight scenarios")


def table_missing() -> None:
    run = missing_run()
    sc = {s["id"]: s for s in run["results"]["scenarios"]}
    header = (r"Inputs left blank (cumulative) & Macro AUROC (95\% CI) & Change from all inputs (95\% CI) "
              r"& Answered ``uncertain'', \% (DM / HTN / CVD) & Coverage of the 90\% sets (DM / HTN / CVD) \\")
    lines = [r"\begin{tabular}{lcccc}", r"\toprule", header, r"\midrule"]
    for sid, _, label in MI_STEPS:
        s = sc[sid]
        change = "--" if sid == "S0" else ci_cell(s["macro_minus_S0"]["difference"], *s["macro_minus_S0"]["ci95"], signed=True)
        unc = " / ".join(f"{100 * s['per_label'][t]['uncertain_rate']:.0f}" for t, _ in DISEASES)
        cov = " / ".join(f3(s["per_label"][t]["coverage"]) for t, _ in DISEASES)
        lines.append(f"{label} & {ci_cell(s['macro_auroc'], *s['macro_auroc_ci95'])} & {change} & {unc} & {cov} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("missing_inputs.tex", "\n".join(lines) + "\n")


def missing_numbers(put: Any) -> None:
    """Macros for the blank-inputs test of the shipped strict model (cycle J as a comparison set)."""
    run = missing_run()
    res = run["results"]
    put("MiBoot", f"{run['bootstrap_resamples']:,}")
    put("MiN", f"{run['n']:,}")
    put("MiFloor", f3(res["statements"]["1_floor"]["age_sex_bmi_macro_auroc"]))
    floor = res["statements"]["1_floor"]["age_sex_bmi_macro_auroc"]
    put("MiFloorGap", f3(floor - next(x for x in res["scenarios"] if x["id"] == "S7")["macro_auroc"]))
    for sid, tag, _ in MI_STEPS:
        s = next(x for x in res["scenarios"] if x["id"] == sid)
        put(f"Mi{tag}Macro", f3(s["macro_auroc"]))
        put(f"Mi{tag}MacroLo", f3(s["macro_auroc_ci95"][0]))
        put(f"Mi{tag}MacroHi", f3(s["macro_auroc_ci95"][1]))
        put(f"Mi{tag}Joint", f3(s["coverage_joint"]))
        if sid != "S0":
            d = s["macro_minus_S0"]
            put(f"Mi{tag}Diff", sgn4(d["difference"]))
            put(f"Mi{tag}DiffLo", sgn4(d["ci95"][0]))
            put(f"Mi{tag}DiffHi", sgn4(d["ci95"][1]))
        for t, short in DISEASES:
            put(f"Mi{tag}Unc{short}", pct1(s["per_label"][t]["uncertain_rate"]))
            put(f"Mi{tag}Cov{short}", f3(s["per_label"][t]["coverage"]))
            put(f"Mi{tag}Auc{short}", f3(s["per_label"][t]["auroc"]))
            put(f"Mi{tag}Ece{short}", f3(s["per_label"][t]["ece"]))
            put(f"Mi{tag}Pred{short}", pct1(s["per_label"][t]["mean_predicted"]))
            put(f"Mi{tag}Obs{short}", pct1(s["per_label"][t]["observed"]))


def baseline_numbers(put: Any) -> None:
    """Macros for the neural-model and clinical-risk-score comparison (public NHANES, cycle J as a comparison, not an untouched test)."""
    run = baselines_run()
    put("BsBoot", f"{run['resamples']:,}")
    put("BsNTest", f"{run['n_test']:,}")
    for key, tag, _ in BS_MODELS:
        m = run["models"][key]
        put(f"Bs{tag}Macro", f3(m["macro_auroc"]))
        put(f"Bs{tag}MacroLo", f3(m["macro_auroc_ci95"][0]))
        put(f"Bs{tag}MacroHi", f3(m["macro_auroc_ci95"][1]))
        put(f"Bs{tag}Ece", f3(m["macro_ece"]))
        if key != "xgboost_cascade":
            d = m["cascade_minus_this"]
            put(f"Bs{tag}Diff", sgn4(d["difference"]))
            put(f"Bs{tag}DiffLo", sgn4(d["ci95"][0]))
            put(f"Bs{tag}DiffHi", sgn4(d["ci95"][1]))
    for key, tag in RS_SCORES:
        c = run["clinical_scores"][key]
        put(f"Rs{tag}AgeLo", str(c["age_range"][0]))
        put(f"Rs{tag}AgeHi", str(c["age_range"][1]))
        put(f"Rs{tag}N", f"{c['n_rows']:,}")
        put(f"Rs{tag}Share", pct0(c["share_of_test"]))
        put(f"Rs{tag}Prev", pct1(c["cvd_prevalence"]))
        for name, k in (("Auc", "score"), ("Casc", "xgboost_cascade"), ("Lr", "logistic_regression"), ("Simple", "age_sex_bmi")):
            put(f"Rs{tag}{name}", f3(c["auroc"][k]))
        put(f"Rs{tag}AucLo", f3(c["auroc_ci95"]["score"][0]))
        put(f"Rs{tag}AucHi", f3(c["auroc_ci95"]["score"][1]))
        d = c["cascade_minus_score"]
        put(f"Rs{tag}Diff", sgn4(d["difference"]))
        put(f"Rs{tag}DiffLo", sgn4(d["ci95"][0]))
        put(f"Rs{tag}DiffHi", sgn4(d["ci95"][1]))


# ---------------------------------------------------------------- Macros for numbers quoted in the text
# ------------------------------------------------------------------ work added 2026-12-22/23 (screening model, blank-aware sets,
# newer data, inflation audit, participant table, sample size, pregnancy, literature screen)
def latest(prefix: str, exclude: str = "\0") -> dict[str, Any]:
    """Newest reports/<prefix>_<stamp>.json that is not a --quick run (and whose name does not contain `exclude`)."""
    for path in sorted(R.glob(f"{prefix}_*.json"), reverse=True):
        if exclude in path.name:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if not data.get("quick_mode"):
            return {"_file": path.name, **data}
    raise FileNotFoundError(f"no full reports/{prefix}_*.json")


def pm(x: float, d: int = 3) -> str:
    """Signed number for LaTeX, rounding to zero shown unsigned."""
    s = f"{x:+.{d}f}"
    if float(s) == 0:
        s = f"{0:.{d}f}"
    return s.replace("-", "$-$")


def ci3(lo: float, hi: float, signed: bool = False) -> str:
    fmt = (lambda v: pm(v)) if signed else f3
    return f"({fmt(lo)}, {fmt(hi)})"


SCREEN_DISEASES = (("diabetes", "Diabetes"), ("hypertension", "Hypertension"))


def table_screening_model() -> None:
    s1, s2 = latest("screening_model", exclude="_J_")["results"], latest("screening_model_J")["results"]
    header = (r"Disease & Undiagnosed cases / adults without a known diagnosis & Shipped design & Screening model & Difference (95\% CI) "
              r"& Undiagnosed found in top 20\%, shipped $\rightarrow$ screening \\")
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule", header, r"\midrule",
             r"\multicolumn{6}{l}{Stage 1: leave-one-cycle-out on 2005--2016} \\"]
    for d, name in SCREEN_DISEASES:
        r = s1[d]
        top = r["share_of_undiagnosed_found"]["top 20%"]
        lines.append(f"{name} & {r['undiagnosed_cases']:,} / {r['n_adults_who_do_not_know']:,} & {f3(r['auroc_A_shipped_design'])} & "
                     f"{f3(r['auroc_B_screening_model'])} & {pm(r['difference_B_minus_A'])} {ci3(*r['difference_ci95'], signed=True)} & "
                     f"{100 * top['A']:.1f}\\% $\\rightarrow$ {100 * top['B']:.1f}\\% \\\\")
    lines.append(r"\multicolumn{6}{l}{Stage 2: fitted on 2005--2016, scored once on 2017--2018} \\")
    for d, name in SCREEN_DISEASES:
        r = s2[d]
        top = r["share_of_undiagnosed_found"]["top 20%"]
        lines.append(f"{name} & {r['undiagnosed_cases']:,} / {r['n_adults_who_do_not_know']:,} & {f3(r['auroc_A_committed_model'])} & "
                     f"{f3(r['auroc_B_screening_model'])} & {pm(r['difference_B_minus_A'])} {ci3(*r['difference_ci95'], signed=True)} & "
                     f"{100 * top['A']:.1f}\\% $\\rightarrow$ {100 * top['B']:.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("screening_model.tex", "\n".join(lines) + "\n")


def mask_run() -> dict[str, Any]:
    run = latest("mask_conformal", exclude="_dev_")
    if run.get("stage", "").startswith("dev"):
        raise FileNotFoundError("newest mask_conformal report is a development run")
    return run


def nested_patterns() -> dict[str, str]:
    from models.conformal_masked import GROUP_NAMES, pattern_of
    sizes = {"S0": 0, "S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 6, "S6": 7, "S7": 8}
    return {k: str(pattern_of(list(GROUP_NAMES[:n]))) for k, n in sizes.items()}


def mask_summary(res: dict[str, Any], variant: str) -> dict[str, Any]:
    pats = nested_patterns()
    by = res[variant]
    cov0, unc0 = by[pats["S0"]]["coverage"], by[pats["S0"]]["uncertain"]
    worst = {t: min(by[p]["coverage"][t] for p in pats.values()) for t, _ in DISEASES}
    g = res["group_coverage_S0"][variant]["age: 60+"]
    return {"cov0": cov0, "unc0": unc0, "worst": worst, "age60": g}


def table_mask_conformal() -> None:
    res = mask_run()["results"]
    st = res["statements"]
    rows = [("Shipped sets (committed)", "shipped (committed)", None), ("Blank-aware", "blank-aware", st["blank-aware"]),
            ("Blank-aware + 60+ rule (switched on, post hoc)", "blank-aware + 60+", st["blank-aware + 60+"])]
    header = (r"Uncertain sets & Coverage, complete records (DM / HTN / CVD) & Answered ``uncertain'', \% & Worst coverage over the 8 "
              r"blank-input steps & Coverage at age 60+ (DM / CVD) & Pre-set statements 1 / 2 / 3 \\")
    lines = [r"\begin{tabular}{lccccc}", r"\toprule", header, r"\midrule"]
    for label, key, s in rows:
        m = mask_summary(res, key)
        stm = "--" if s is None else " / ".join("pass" if s[k]["holds"] else "fail" for k in ("1_blanks", "2_complete_records", "3_age_60_plus"))
        cov = " / ".join(f3(m["cov0"][t]) for t, _ in DISEASES)
        unc = " / ".join(f"{100 * m['unc0'][t]:.1f}" for t, _ in DISEASES)
        worst = " / ".join(f3(m["worst"][t]) for t, _ in DISEASES)
        lines.append(f"{label} & {cov} & {unc} & {worst} & {f3(m['age60']['diabetes'])} / {f3(m['age60']['cvd'])} & {stm} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("mask_conformal.tex", "\n".join(lines) + "\n")


def table_newer_data() -> None:
    res = latest("newer_data")["results"]
    rows = [("Shipped (2005--2016)", "A_shipped"), ("Every year (1999--2018 + other half of 2021--2023)", "B_every_year"),
            ("Every year without 1999--2004", "B_noAC")]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r"Training data & Macro AUROC & Diabetes & Hypertension & CVD & ECE (DM / HTN / CVD) \\", r"\midrule"]
    for label, key in rows:
        r = res[key]
        lines.append(f"{label} & {f3(r['macro_auroc'])} & " + " & ".join(f3(r["auroc"][t]) for t, _ in DISEASES) + " & "
                     + " / ".join(f3(r["ece"][t]) for t, _ in DISEASES) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("newer_data.tex", "\n".join(lines) + "\n")


INFLATION_ROWS = (("S0 honest", "Honest reference: strict inputs, later-years test"),
                  ("S1 label-defining inputs", "Inputs that define the label (glucose, HbA1c, blood pressure)"),
                  ("S2 consequence inputs", "Inputs that follow from care (cholesterol treatment, chest pain)"),
                  ("S3 random split", "Random split instead of later years"),
                  ("S4 SMOTE before split", "Synthetic oversampling before the split"),
                  ("S5 best of 8 on test", "Best of 8 models chosen on the test set"),
                  ("ALL shortcuts", "All shortcuts together"))


def table_inflation() -> None:
    run = latest("inflation_audit")
    res = run["results"]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Scenario & Macro AUROC & Diabetes & Hypertension & CVD & Accuracy & Accuracy of always answering ``healthy'' \\", r"\midrule"]
    for key, label in INFLATION_ROWS:
        r = res[key]
        lines.append(f"{label} & {f3(r['macro_auroc'])} & " + " & ".join(f3(r["per_disease"][t]["auroc"]) for t, _ in DISEASES)
                     + f" & {f3(r['macro_accuracy'])} & {f3(r['macro_always_healthy_accuracy'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("inflation.tex", "\n".join(lines) + "\n")


CHAR_ROWS = ("N", "Age, years, mean (SD)", "Male, %", "BMI, kg/m², mean (SD)", "Systolic BP, mmHg, mean (SD)", "HbA1c, %, median (IQR)",
             "Race/ethnicity: Non-Hispanic White, %", "Race/ethnicity: Non-Hispanic Black, %", "Race/ethnicity: Mexican American, %",
             "Education: College graduate or above, %", "Ever smoked (100+ cigarettes), %", "Relative has diabetes, %",
             "Diabetes, n (%)", "Hypertension, n (%)", "Cardiovascular disease, n (%)", "Missing: SBP_MEAN, %", "Missing: LBXGH, %",
             "Missing: LBXSCR, %")
CHAR_LABEL = {"Missing: SBP_MEAN, %": "Blood pressure missing, %", "Missing: LBXGH, %": "HbA1c missing, %",
              "Missing: LBXSCR, %": "Creatinine missing, %", "BMI, kg/m², mean (SD)": "BMI, kg/m$^2$, mean (SD)"}


def table_characteristics() -> None:
    tab = load("table1.json")
    cols = list(tab)
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Characteristic & " + " & ".join(c.replace("2005-2016", "2005--2016").replace("2017-18", "2017--2018").replace("2021-23", "2021--2023")
                                              for c in cols) + r" \\", r"\midrule"]
    for row in CHAR_ROWS:
        label = CHAR_LABEL.get(row, row).replace("%", r"\%")
        cells = [tab[c].get(row, "").replace("%", r"\%").replace("-", "--") for c in cols]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("characteristics.tex", "\n".join(lines) + "\n")


def new_work_numbers(put: Any) -> None:
    """Macros for the work added on 2026-12-22/23; every value read from reports/."""
    s1, s2 = latest("screening_model", exclude="_J_")["results"], latest("screening_model_J")["results"]
    for d, tag in (("diabetes", "DM"), ("hypertension", "HTN")):
        put(f"ScmOne{tag}A", f3(s1[d]["auroc_A_shipped_design"]))
        put(f"ScmOne{tag}B", f3(s1[d]["auroc_B_screening_model"]))
        put(f"ScmOne{tag}Diff", pm(s1[d]["difference_B_minus_A"]).replace("$-$", "-"))
        put(f"ScmTwo{tag}A", f3(s2[d]["auroc_A_committed_model"]))
        put(f"ScmTwo{tag}B", f3(s2[d]["auroc_B_screening_model"]))
        put(f"ScmTwo{tag}Diff", pm(s2[d]["difference_B_minus_A"]).replace("$-$", "-"))
        lo, hi = s2[d]["difference_ci95"]
        put(f"ScmTwo{tag}Lo", pm(lo).replace("$-$", "-"))
        put(f"ScmTwo{tag}Hi", pm(hi).replace("$-$", "-"))
        put(f"ScmOne{tag}Cycles", str(s1[d]["cycles_B_not_worse"]))
    res = mask_run()["results"]
    ship, rep = mask_summary(res, "shipped (committed)"), mask_summary(res, "blank-aware + 60+")
    for t, tag in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
        put(f"MkShipWorst{tag}", f3(ship["worst"][t]))
        put(f"MkRepWorst{tag}", f3(rep["worst"][t]))
        put(f"MkRepCov{tag}", f3(rep["cov0"][t]))
        put(f"MkRepUnc{tag}", f"{100 * rep['unc0'][t]:.1f}\\%")
    for t, tag in (("diabetes", "DM"), ("cvd", "CVD")):
        put(f"MkShipSixty{tag}", f3(ship["age60"][t]))
        put(f"MkRepSixty{tag}", f3(rep["age60"][t]))
    loss = res["statements"]["blank-aware + 60+"]["3_age_60_plus"]["worst_group_loss_vs_reference"]["cvd"]
    put("MkStatThreeLoss", f3(loss))
    put("MkStatThreeMiss", f3(loss - 0.02))
    nd = latest("newer_data")
    r = nd["results"]
    put("NdA", f3(r["A_shipped"]["macro_auroc"]))
    put("NdB", f3(r["B_every_year"]["macro_auroc"]))
    put("NdDiff", pm(r["B_minus_A"]["difference"]).replace("$-$", "-"))
    put("NdLo", pm(r["B_minus_A"]["ci95"][0]).replace("$-$", "-"))
    put("NdHi", pm(r["B_minus_A"]["ci95"][1]).replace("$-$", "-"))
    put("NdCovADM", f3(r["A_shipped"]["coverage"]["diabetes"]))
    put("NdCovBDM", f3(r["B_every_year"]["coverage"]["diabetes"]))
    put("NdEceACVD", f3(r["A_shipped"]["ece"]["cvd"]))
    put("NdEceBCVD", f3(r["B_every_year"]["ece"]["cvd"]))
    put("NdN", f"{nd['n']['L']:,}")
    dc = latest("data_curve")["results"]
    put("DcHalf", f"{dc['learning_curve']['0.5']['mean_macro_auroc']:.4f}")
    put("DcThreeQ", f"{dc['learning_curve']['0.75']['mean_macro_auroc']:.4f}")
    put("DcFull", f"{dc['full_D_I']['macro_auroc']:.4f}")
    put("DcNewest", f"{dc['recency']['I']['macro_auroc']:.4f}")
    put("DcOlderDiff", pm(dc["older_years_A_C_plus_D_I"]["minus_full_D_I"], 4).replace("$-$", "-"))
    infl = latest("inflation_audit")["results"]
    put("InHonest", f3(infl["S0 honest"]["macro_auroc"]))
    put("InLabel", f3(infl["S1 label-defining inputs"]["macro_auroc"]))
    put("InConseq", f3(infl["S2 consequence inputs"]["macro_auroc"]))
    put("InRandom", f3(infl["S3 random split"]["macro_auroc"]))
    put("InSmote", f3(infl["S4 SMOTE before split"]["macro_auroc"]))
    put("InSmoteCVD", f3(infl["S4 SMOTE before split"]["per_disease"]["cvd"]["auroc"]))
    put("InBest", f3(infl["S5 best of 8 on test"]["macro_auroc"]))
    put("InAll", f3(infl["ALL shortcuts"]["macro_auroc"]))
    put("InAllAcc", f"{100 * infl['ALL shortcuts']['macro_accuracy']:.0f}\\%")
    put("InHonestAcc", f"{100 * infl['S0 honest']['macro_accuracy']:.0f}\\%")
    put("InHealthyAcc", f"{100 * infl['S0 honest']['macro_always_healthy_accuracy']:.0f}\\%")
    pg = latest("pregnancy_sensitivity")["results"]
    put("PgTrain", f"{pg['counts']['pregnant_train']:,}")
    put("PgTest", str(pg["counts"]["pregnant_test"]))
    put("PgDiff", pm(pg["B_minus_A"]["difference"], 4).replace("$-$", "-"))
    put("PgLo", pm(pg["B_minus_A"]["ci95"][0], 4).replace("$-$", "-"))
    put("PgHi", pm(pg["B_minus_A"]["ci95"][1], 4).replace("$-$", "-"))
    ss = load("sample_size.json")["per_disease"]
    put("SsDevMax", f"{max(v['development']['n_required'] for v in ss.values()):,.0f}")
    put("SsEvalMax", f"{max(v['evaluation']['n_required'] for v in ss.values()):,.0f}")
    put("SsDevRatioMin", f"{min(v['train_n_available'] / v['development']['n_required'] for v in ss.values()):.0f}")
    tab = load("table1.json")
    tr, te, la = tab["Training 2005-2016"], tab["Test 2017-18"], tab["Later set 2021-23"]
    put("TaMissBpTrain", tr["Missing: SBP_MEAN, %"] + "\\%")
    put("TaMissBpL", la["Missing: SBP_MEAN, %"] + "\\%")
    put("TaMissCrTrain", tr["Missing: LBXSCR, %"] + "\\%")
    put("TaMissCrL", la["Missing: LBXSCR, %"] + "\\%")
    put("TaAgeTrain", tr["Age, years, mean (SD)"].split(" ")[0])
    put("TaAgeTest", te["Age, years, mean (SD)"].split(" ")[0])
    put("TaAgeL", la["Age, years, mean (SD)"].split(" ")[0])
    lin = load("literature_lineage.json")
    put("LinCiting", f"{lin['screen']['citing_articles']:,}")
    put("LinNhanes", str(lin["screen"]["nhanes_auc_target_disease"]))
    put("LinTripod", str(lin["screen"]["abstracts_mentioning_tripod_or_probast"]))
    put("LinAbstracts", str(lin["screen"]["with_abstract"]))
    put("LinProbastHigh", f"{100 * lin['adherence_reviews']['probast_high_risk_share']:.0f}\\%")
    put("LinTripodMedian", f"{100 * lin['adherence_reviews']['tripod_median_adherence']:.1f}\\%")
    pub = lin["published_numbers"]
    put("LinYu", f3(pub["yu2010_diabetes_scheme1"]))
    put("LinDinhNoLab", f3(pub["dinh2019_diabetes_nolab_xgb"]))
    put("LinDinhLab", f3(pub["dinh2019_diabetes_lab_xgb"]))
    put("LinTriDM", f3(pub["triscreen2026_diabetes_2021_23"]))
    put("LinTriCVD", f3(pub["triscreen2026_cvd_2021_23"]))
    put("LinTriMtlGain", f"{pub['triscreen2026_mtl_minus_single_diabetes']:.3f}")


YARD_ROWS = (("YU", "Yu et al. 2010: support vector machine, 8 non-laboratory inputs", "LinYu"),
             ("DINH-NOLAB", "Dinh et al. 2019: XGBoost, no laboratory inputs", None),
             ("DINH-LAB", "Dinh et al. 2019: XGBoost with laboratory inputs", None),
             ("TRI-MTL", "TriScreen-MTL 2026: shared-bottom network, 31 inputs", None),
             ("TRI-XGB", "XGBoost on the TriScreen-MTL inputs", None))
YARD_PUBLISHED = {("YU", "diabetes"): "yu2010_diabetes_scheme1", ("DINH-NOLAB", "diabetes"): "dinh2019_diabetes_nolab_xgb",
                  ("DINH-LAB", "diabetes"): "dinh2019_diabetes_lab_xgb", ("DINH-NOLAB", "cvd"): "dinh2019_cvd_nolab_ensemble",
                  ("DINH-LAB", "cvd"): "dinh2019_cvd_lab_ensemble", ("TRI-MTL", "diabetes"): "triscreen2026_diabetes_2021_23",
                  ("TRI-MTL", "cvd"): "triscreen2026_cvd_2021_23"}


def table_yardstick() -> None:
    run = latest("yardstick")
    res, pairs, pub = run["results"], run["paired"], load("literature_lineage.json")["published_numbers"]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Recipe, re-built on our split & Diabetes (ours minus recipe) & Published diabetes & CVD (ours minus recipe) & Published CVD \\",
             r"\midrule",
             f"Ours (cascade, strict) & {f3(res['OURS']['diabetes']['auroc'])} & -- & {f3(res['OURS']['cvd']['auroc'])} & -- " + r"\\"]
    for key, label, _ in YARD_ROWS:
        cells = []
        for d in ("diabetes", "cvd"):
            r = res.get(key, {}).get(d) if isinstance(res.get(key), dict) else None
            if r is None:
                cells += ["--", "--"]
                continue
            pr = pairs[f"OURS - {key} {d}"]
            cells.append(f"{f3(r['auroc'])} ({pm(pr['ours_minus_recipe'])})")
            k = YARD_PUBLISHED.get((key, d))
            cells.append(f3(pub[k]) if k else "--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("yardstick.tex", "\n".join(lines) + "\n")


def yardstick_numbers(put: Any) -> None:
    run = latest("yardstick")
    res, pairs = run["results"], run["paired"]
    put("YsYu", f3(res["YU"]["diabetes"]["auroc"]))
    put("YsDinhLab", f3(res["DINH-LAB"]["diabetes"]["auroc"]))
    put("YsDinhNoLab", f3(res["DINH-NOLAB"]["diabetes"]["auroc"]))
    put("YsTriMtlDM", f3(res["TRI-MTL"]["diabetes"]["auroc"]))
    put("YsTriXgbDM", f3(res["TRI-XGB"]["diabetes"]["auroc"]))
    put("YsTriMtlCVD", f3(res["TRI-MTL"]["cvd"]["auroc"]))
    put("YsTriXgbCVD", f3(res["TRI-XGB"]["cvd"]["auroc"]))
    put("YsOursDM", f3(res["OURS"]["diabetes"]["auroc"]))
    put("YsOursCVD", f3(res["OURS"]["cvd"]["auroc"]))
    diffs = [v["ours_minus_recipe"] for k, v in pairs.items() if k.startswith("OURS - ")]
    put("YsMinGain", f3(min(diffs)))
    put("YsMaxGain", f3(max(diffs)))
    u = res["undiagnosed_diabetes"]
    put("YsUndN", f"{u['n']:,}")
    put("YsUndCases", str(u["cases"]))
    put("YsUndScreen", f3(u["OURS screening"]["auroc"]))
    put("YsUndKnBest", f3(max(v["auroc"] for k, v in u.items() if k.startswith("KN-"))))


# ------------------------------------------------------------------ department (KSRCE) format paper: tables ks_*.tex, figures ks_*.png
KS_MODELS = (("logistic_regression", "Group 1: logistic regression (conventional)"), ("random_forest", "Random forest"),
             ("lightgbm", "LightGBM"), ("catboost", "CatBoost"), ("xgboost_independent", "Independent XGBoost (no chain)"))


def cardiometa_reported() -> str:
    """AUROC that Hossain et al. (CardioMeta, arXiv 2607.15721v2) report for their leakage-reduced temporal test, as read
    from the full text into reports/baselines_positioning_*.json (row 'Headline AUROC')."""
    row = next(r for r in baselines_run()["positioning"] if r[0] == "Headline AUROC")
    m = re.search(r"\((0\.\d{3}) / (0\.\d{3}) / (0\.\d{3})\)", row[2])
    if not m:
        raise SystemExit(f"CardioMeta headline AUROC not found in: {row[2]}")
    return " / ".join(m.groups())


def table_ks_related() -> None:
    pub = load("literature_lineage.json")["published_numbers"]
    rows = [
        ("Yu et al. (2010)", "NHANES 1999--2004; support vector machine", "Diabetes", "Yes (no laboratory inputs)", "No",
         f"{f3(pub['yu2010_diabetes_scheme1'])}"),
        ("Dinh et al. (2019)", "NHANES 1999--2014; random 10-fold cross-validation", "Diabetes, cardiovascular disease",
         "Glucose left out, HbA1c not stated", "No",
         (f"{f3(pub['dinh2019_diabetes_nolab_xgb'])} / {f3(pub['dinh2019_diabetes_lab_xgb'])} (diabetes, without / with "
          f"laboratory inputs), {f3(pub['dinh2019_cvd_nolab_ensemble'])} / {f3(pub['dinh2019_cvd_lab_ensemble'])} "
          "(cardiovascular disease)")),
        ("Yoo et al. (2026)", "NHANES 1988--2018; external 2021--2023 and Korea", "Prediabetes or diabetes",
         "Yes (seven self-assessment inputs)", "No",
         (f"{f3(pub['medwacs2026_internal'])} internal, {f3(pub['medwacs2026_external_us_2021_23'])} US external, "
          f"{f3(pub['medwacs2026_external_korea_2023'])} Korean external")),
        ("Iqbal (2026)", "NHANES 2017--2020, temporal test 2021--2023; multitask network", "Diabetes, chronic kidney disease, cardiovascular disease",
         "HbA1c left out", "No", " / ".join(f3(pub[k]) for k in ("triscreen2026_diabetes_2021_23", "triscreen2026_ckd_2021_23",
                                                                 "triscreen2026_cvd_2021_23"))),
        ("Hossain et al. (2026), preprint", ("NHANES 2011--2018, temporal test 2017--2020 (overlapping years), and MIMIC-IV hospital records; "
                                             "shared neural encoder"), "Diabetes, hypertension, cardiovascular disease",
         "Yes (HbA1c, glucose, blood pressure and their medicines)", "No (bootstrap intervals only)", cardiometa_reported()),
    ]
    m = load("metrics.json")["modes"]["strict"]["xgboost_cascade"]["per_label"]
    rows.append(("Proposed framework", "NHANES 2005--2016, test 2017--2018; later, earlier and Korean tests",
                 "Diabetes, hypertension, cardiovascular disease", "Yes (strict mode)", "Yes (conformal prediction sets)", " / ".join(f3(m[t]["auroc"]) for t, _ in DISEASES)))
    lines = [r"\begin{tabular}{llllll}", r"\toprule",
             (r"Study & Data and test & Diseases & Tests that define the label left out & Gives an uncertain answer & "
              r"Reported AUROC \\"), r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_related.tex", "\n".join(lines) + "\n")


def table_ks_performance() -> None:
    """Table 7 of the KSRCE paper: every model on the whole 2017-2018 test, Group 2 included, with measured values only.

    The paired differences of Group 2 from each model are given in the result text (reports/paired_comparison.json)."""
    m = load("metrics.json")["modes"]["strict"]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             (r"Model & Diabetes AUROC & Hypertension AUROC & Cardiovascular disease AUROC & Macro AUROC (95\% "
              r"confidence interval) & Macro F1 score & Mean calibration error \\"), r"\midrule"]
    for key, label in (*KS_MODELS, ("xgboost_cascade", "Group 2: classifier-chain cascade (proposed)")):
        r = m[key]
        a, ml, bs = r["per_label"], r["multilabel"], r["bootstrap"]
        ece = sum(a[t]["ece"] for t, _ in DISEASES) / 3
        lines.append(f"{label} & " + " & ".join(f3(a[t]["auroc"]) for t, _ in DISEASES)
                     + f" & {f3(ml['macro_auroc'])} {ci3(*bs['macro_auroc']['ci'])} & {f3(ml['macro_f1'])} & {f3(ece)} "
                     + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_performance.tex", "\n".join(lines) + "\n")


def fold_run() -> dict[str, Any]:
    return latest("fold_ttest")


def table_ks_groupstats() -> None:
    gs = fold_run()["results"]["group_statistics"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule", r"Group & N (folds) & Mean macro AUROC & SD & Variance & Std. error mean \\", r"\midrule"]
    for key in ("Group 1: logistic regression", "Group 2: cascade (proposed)", "Independent XGBoost"):
        g = gs[key]
        lines.append(f"{key} & {g['n']} & {g['mean']:.4f} & {g['sd']:.4f} & {g['variance']:.6f} & {g['std_error']:.4f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_groupstats.tex", "\n".join(lines) + "\n")


def p_text(p: float) -> str:
    return "$<$ 0.001" if p < 0.001 else f"{p:.3f}"


def table_ks_ttest() -> None:
    r = fold_run()["results"]
    header = r"Paired comparison & Pairs & Mean difference & SD of difference & Std. error & 95\% CI of difference & t & df & Sig. (2-tailed) \\"
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule", header, r"\midrule"]
    for key, label in (("primary_group2_minus_group1", "Group 2 minus Group 1"),
                       ("secondary_cascade_minus_independent_xgboost", "Group 2 minus independent XGBoost")):
        t = r[key]
        lines.append(f"{label} & {t['pairs']} & {pm(t['mean_difference'], 4)} & {t['sd_difference']:.4f} & {t['std_error']:.4f} & "
                     f"{pm(t['ci95'][0], 4)} to {pm(t['ci95'][1], 4)} & {t['t']:.3f} & {t['df']} & {p_text(t['p_two_tailed'])} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_ttest.tex", "\n".join(lines) + "\n")


def table_ks_validation() -> None:
    mac: dict[str, str] = {}
    validation_numbers(lambda k, v: mac.__setitem__(k, v))
    pc = load("paired_comparison.json")
    lr = pc["comparators"]["logistic_regression"]
    rows = [("Test cycle 2017--2018 (held out)", f"{pc['n_test']:,}", f3(pc["cascade_macro_auroc"]),
             f"{pm(lr['difference_cascade_minus_this'], 4)} ({pm(lr['difference_ci95'][0], 4)}, {pm(lr['difference_ci95'][1], 4)})"),
            ("Test cycle 2017--2018, same model without the 3 inputs (for comparison with the two rows below)", mac["LcJN"],
             mac["LcJMacro"], f"{mac['LcJPairLR']} ({mac['LcJPairLRLo']}, {mac['LcJPairLRHi']})"),
            ("Later cycle 2021--2023 (scored once; model without the 3 inputs not collected in this cycle)", mac["LcN"], mac["LcMacro"], f"{mac['LcPairLR']} ({mac['LcPairLRLo']}, {mac['LcPairLRHi']})"),
            ("Earlier cycles 1999--2004 (scored once; model without the 3 inputs not collected in these cycles)", mac["EcN"], mac["EcMacro"], f"{mac['EcPairLR']} ({mac['EcPairLRLo']}, {mac['EcPairLRHi']})"),
            (f"Korea KNHANES ({mac['KnReduced']}-input model, scored once)", mac["KnN"], mac["KnMacro"],
             f"{mac['KnPairLR']} ({mac['KnPairLRLo']}, {mac['KnPairLRHi']})")]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Test set & Number of adults & Macro AUROC of Group 2 & Group 2 minus Group 1 (95\% confidence interval) \\",
             r"\midrule"]
    lines += [" & ".join(c.replace("-", "$-$") if c.startswith("-") else c for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_validation.tex", "\n".join(lines) + "\n")


def fig_ks() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    r = fold_run()["results"]
    gs = r["group_statistics"]
    g1, g2 = gs["Group 1: logistic regression"], gs["Group 2: cascade (proposed)"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.bar(["Group 1\nlogistic regression", "Group 2\ncascade (proposed)"], [g1["mean"], g2["mean"]], yerr=[g1["sd"], g2["sd"]],
           capsize=6, color=["#9aa5b1", "#1f5fa8"], width=0.55)
    for x, g in enumerate((g1, g2)):
        ax.text(x, g["mean"] + g["sd"] + 0.004, f"{g['mean']:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0.75, 0.90)
    ax.set_ylabel("Mean macro AUROC over 30 folds", fontsize=8)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "ks_groups.png", dpi=300)
    plt.close(fig)

    folds = r["per_fold_macro_auroc"]
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    xs = range(1, len(folds["Group 1: logistic regression"]) + 1)
    ax.plot(xs, folds["Group 2: cascade (proposed)"], "o-", ms=3, lw=1.2, color="#1f5fa8", label="Group 2: cascade (proposed)")
    ax.plot(xs, folds["Group 1: logistic regression"], "s--", ms=3, lw=1.0, color="#7b8794", label="Group 1: logistic regression")
    ax.set_xlabel("Part of the 2017--2018 test adults".replace("--", "\u2013"), fontsize=8)
    ax.set_ylabel("Macro AUROC", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ks_folds.png", dpi=300)
    plt.close(fig)

    infl = latest("inflation_audit")["results"]
    labels = [lab for _, lab in INFLATION_ROWS]
    vals = [infl[k]["macro_auroc"] for k, _ in INFLATION_ROWS]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    colors = ["#1f5fa8"] + ["#c0562b"] * (len(vals) - 2) + ["#7a1f0f"]
    ax.barh(range(len(vals))[::-1], vals, color=colors, height=0.6)
    ax.set_yticks(range(len(vals))[::-1])
    ax.set_yticklabels([lab.replace(" (glucose, HbA1c, blood pressure)", "").replace(" (cholesterol treatment, chest pain)", "")
                        for lab in labels], fontsize=7)
    for i, v in zip(range(len(vals))[::-1], vals, strict=True):
        ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_xlim(0.80, 1.0)
    ax.set_xlabel("Macro AUROC on the same adults", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "ks_shortcuts.png", dpi=300)
    plt.close(fig)


def fold_numbers(put: Any) -> None:
    r = fold_run()["results"]
    gs = r["group_statistics"]
    for key, tag in (("Group 1: logistic regression", "GOne"), ("Group 2: cascade (proposed)", "GTwo"), ("Independent XGBoost", "Xgb")):
        put(f"Ft{tag}Mean", f"{gs[key]['mean']:.4f}")
        put(f"Ft{tag}Sd", f"{gs[key]['sd']:.4f}")
        put(f"Ft{tag}Var", f"{gs[key]['variance']:.6f}")
    t = r["primary_group2_minus_group1"]
    put("FtDiff", pm(t["mean_difference"], 4).replace("$-$", "-"))
    put("FtDiffLo", pm(t["ci95"][0], 4).replace("$-$", "-"))
    put("FtDiffHi", pm(t["ci95"][1], 4).replace("$-$", "-"))
    put("FtT", f"{t['t']:.3f}")
    put("FtDf", str(t["df"]))
    put("FtP", "p < 0.001" if t["p_two_tailed"] < 0.001 else f"p = {t['p_two_tailed']:.3f}")
    put("FtHigher", str(t["folds_where_first_is_higher"]))
    put("FtFolds", str(t["pairs"]))
    g = r["group_statistics"]
    put("FtPctGain", f"{100 * (g['Group 2: cascade (proposed)']['mean'] / g['Group 1: logistic regression']['mean'] - 1):.1f}\\%")
    x = r["secondary_cascade_minus_independent_xgboost"]
    put("FtXgbDiff", pm(x["mean_difference"], 4).replace("$-$", "-"))
    put("FtXgbT", f"{x['t']:.3f}")
    put("FtXgbP", f"{x['p_two_tailed']:.3f}")
    put("FtFoldSize", f"{min(r['fold_sizes'])}--{max(r['fold_sizes'])}")
    pub = load("literature_lineage.json")["published_numbers"]
    put("LinMedInt", f3(pub["medwacs2026_internal"]))
    put("LinMedExt", f3(pub["medwacs2026_external_us_2021_23"]))
    put("LinMedKor", f3(pub["medwacs2026_external_korea_2023"]))
    put("LinTriCKD", f3(pub["triscreen2026_ckd_2021_23"]))
    put("LinLiuMl", f3(pub["liu2024_ml_pooled_auc_rf"]))
    put("LinLiuConv", f3(pub["liu2024_conventional_pooled_auc"]))
    put("LinLiuStudies", str(pub["liu2024_studies"]))
    put("LinAsgSent", f"{pub['asgari2025_sentences']:,}")
    put("LinAsgHall", f"{100 * pub['asgari2025_hallucination_rate']:.2f}\\%")
    put("LinAsgOmit", f"{100 * pub['asgari2025_omission_rate']:.2f}\\%")


KS_CHAR_LABELS = (("N &", "Number of adults &"), ("(SD)", "(standard deviation)"), ("BMI,", "Body mass index,"),
                  ("Systolic BP,", "Systolic blood pressure,"), ("(IQR)", "(interquartile range)"),
                  ("n (\\%)", "number (\\%)"), ("(100+ cigarettes)", "(100 or more cigarettes)"),
                  ("kg/m$^2$", "kg/m\u00b2"))


def table_ks_characteristics() -> None:
    """Table 3 of the KSRCE paper: the long paper's characteristics table with every abbreviation written out."""
    text = (TABLES / "characteristics.tex").read_text(encoding="utf-8")
    for old, new in KS_CHAR_LABELS:
        if old not in text:
            raise SystemExit(f"characteristics.tex no longer has {old!r}")
        text = text.replace(old, new)
    write("ks_characteristics.tex", text)


def review_run() -> dict[str, Any]:
    """reports/review_checks_*.json: per-disease paired differences, per-class conformal results, label sources."""
    return latest("review_checks")


def table_ks_uncertain() -> None:
    """Uncertain-answer table of the KSRCE paper: the original version and the version in use, every cell measured.

    Coverage of true cases comes from reports/review_checks_*.json, scored the same way as the other columns (every
    adult with the no-blank cut-off values)."""
    res, rv = mask_run()["results"], review_run()["conformal"]
    rows = [("Original version", "shipped (committed)", rv["original"]),
            ("Version adjusted for blank inputs and for age 60 and above (in use)", "blank-aware + 60+",
             rv["in_use_no_blank_cutoffs_S0"])]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             (r"Version of the uncertain answer & Coverage of all adults (diabetes / hypertension / cardiovascular "
              r"disease) & Coverage of true cases (same order) & Uncertain answers, \% (same order) & Lowest coverage "
              r"when groups of inputs are blank (same order) & Coverage at age 60 and above (diabetes / cardiovascular "
              r"disease) \\"), r"\midrule"]
    for label, key, r in rows:
        m = mask_summary(res, key)
        cov = " / ".join(f3(m["cov0"][t]) for t, _ in DISEASES)
        tp = " / ".join(f3(r[t]["coverage_true_positives"]) for t, _ in DISEASES)
        unc = " / ".join(f"{100 * m['unc0'][t]:.1f}" for t, _ in DISEASES)
        worst = " / ".join(f3(m["worst"][t]) for t, _ in DISEASES)
        lines.append(f"{label} & {cov} & {tp} & {unc} & {worst} & {f3(m['age60']['diabetes'])} / {f3(m['age60']['cvd'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_uncertain.tex", "\n".join(lines) + "\n")


def table_ks_perdisease() -> None:
    """Per-disease AUROC and paired differences (outside review): where the gain over logistic regression comes from."""
    pdz = review_run()["per_disease"]
    names = (("diabetes", "Diabetes"), ("hypertension", "Hypertension"), ("cvd", "Cardiovascular disease"),
             ("macro", "Macro AUROC (mean of the three)"))
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             (r"Disease & AUROC of Group 2 (proposed cascade) & AUROC of Group 1 (logistic regression) & AUROC of plain "
              r"XGBoost & Group 2 minus Group 1 (95\% confidence interval) & Group 2 minus plain XGBoost (95\% confidence "
              r"interval) \\"), r"\midrule"]
    for key, label in names:
        r = pdz[key]
        a, lr, xg = r["auroc"]["cascade"], r["auroc"]["logistic"], r["auroc"]["independent_xgboost"]
        dl, dx = r["cascade_minus_logistic"], r["cascade_minus_independent_xgboost"]
        lines.append(f"{label} & {f3(a)} & {f3(lr)} & {f3(xg)} & {pm(dl['difference'])} {ci3(*dl['ci95'], signed=True)} & "
                     f"{pm(dx['difference'])} {ci3(*dx['ci95'], signed=True)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_perdisease.tex", "\n".join(lines) + "\n")


SG_ORDER = ("Female", "Male", "Age 20-39", "Age 40-59", "Age 60 and above", "Mexican American", "Other Hispanic",
            "Non-Hispanic White", "Non-Hispanic Black", "Other or multiracial")


def table_ks_subgroups() -> None:
    """Results by sex, age band and ethnicity (reports/subgroups_*.json), Group 2 against Group 1 on 2017-2018."""
    sg = latest("subgroups")["subgroups"]
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             (r"Group of adults & Number of adults & Cardiovascular disease cases & Macro AUROC of Group 2 & Macro AUROC of "
              r"Group 1 & Group 2 minus Group 1 (95\% confidence interval) & Mean calibration error of Group 2 \\"), r"\midrule"]
    for name in SG_ORDER:
        r = sg[name]
        lines.append(f"{name.replace('Age 20-39', 'Age 20--39').replace('Age 40-59', 'Age 40--59')} & {r['n']:,} & {r['cases']['cvd']:,} & {f3(r['macro_auroc_group2'])} & "
                     f"{f3(r['macro_auroc_group1'])} & {pm(r['difference'])} {ci3(*r['ci95'], signed=True)} & "
                     f"{f3(r['mean_ece_group2'])} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_subgroups.tex", "\n".join(lines) + "\n")


TUNED = (("Lr", "logistic regression, tuned"), ("Rf", "random forest, tuned"), ("Lgbm", "LightGBM, tuned"),
         ("Cb", "CatBoost, tuned"))
TUNED_DEFAULT_LR = "logistic regression, default (paper Group 1)"


def tuned_runs() -> tuple[dict[str, Any], dict[str, Any]]:
    """The two Colab runs of scripts/colab_tuned_comparators.py (protocol paper/PROTOCOL_TUNED_COMPARATORS.md): the
    logistic regression run (with 2021-2023) and the tree-model run. Refuses an unfinished run or a NOT RUN model."""
    lr, trees = latest("tuned_comparators_lr"), latest("tuned_comparators_rf-lgbm-cb")
    for run in (lr, trees):
        if not run["complete"] or run["trials"] != 20 or run["bootstrap_resamples"] != 1000:
            raise SystemExit(f"{run['_file']}: not a complete 20-trial, 1,000-resample run")
        for name, value in run["results"]["J"].items():
            if isinstance(value, str):
                raise SystemExit(f"{run['_file']}: {name} {value}")
    a, b = lr["results"]["J"]["cascade"]["macro_auroc"], trees["results"]["J"]["cascade"]["macro_auroc"]
    if abs(a - b) > 1e-6:
        raise SystemExit(f"the two runs refit different cascades ({a:.6f} vs {b:.6f})")
    return lr["results"], trees["results"]


def tuned_numbers(put: Any) -> None:
    lr, trees = tuned_runs()
    J = {**lr["J"], **trees["J"]}
    JP = {**lr["J_paired"], **trees["J_paired"]}
    put("TcCascade", f"{J['cascade']['macro_auroc']:.4f}")
    put("TcDefLrMacro", f"{J[TUNED_DEFAULT_LR]['macro_auroc']:.4f}")
    put("TcDefLrDiff", pm(JP[TUNED_DEFAULT_LR]["macro"]["difference"], 4))
    for key, name in TUNED:
        m = JP[name]["macro"]
        put(f"Tc{key}Macro", f"{J[name]['macro_auroc']:.4f}")
        put(f"Tc{key}Diff", pm(m["difference"], 4))
        put(f"Tc{key}Lo", pm(m["ci95"][0], 4))
        put(f"Tc{key}Hi", pm(m["ci95"][1], 4))
    for dis, key in (("diabetes", "Dm"), ("hypertension", "Htn"), ("cvd", "Cvd")):
        v = JP["logistic regression, tuned"][dis]
        put(f"TcLr{key}Diff", pm(v["difference"], 4))
        put(f"TcLr{key}Lo", pm(v["ci95"][0], 4))
        put(f"TcLr{key}Hi", pm(v["ci95"][1], 4))
    for dis, key in (("diabetes", "Dm"), ("hypertension", "Htn")):
        v = JP["CatBoost, tuned"][dis]
        put(f"TcCb{key}Diff", pm(v["difference"], 4))
        put(f"TcCb{key}Lo", pm(v["ci95"][0], 4))
        put(f"TcCb{key}Hi", pm(v["ci95"][1], 4))
    best = lr["tuned_params"]["logistic regression, tuned"]
    put("TcLrC", f"{best['C']:.4f}")
    put("TcLrKnots", str(best["n_knots"]))
    lt, ld = lr["L_paired"]["logistic regression V1, tuned"]["macro"], lr["L_paired"]["logistic regression V1, default"]["macro"]
    put("TcLrLDiff", pm(lt["difference"], 4))
    put("TcLrLLo", pm(lt["ci95"][0], 4))
    put("TcLrLHi", pm(lt["ci95"][1], 4))
    put("TcDefLrLDiff", pm(ld["difference"], 4))
    put("TcCascadeL", f"{lr['L']['cascade V1']['macro_auroc']:.4f}")


def table_ks_tuned() -> None:
    """Table 15 of the KSRCE paper: every comparison model tuned with the XGBoost budget, against Group 2 refit in the
    same Colab run. Every cell is a metric; Group 2's own values are in the caption."""
    lr, trees = tuned_runs()
    J, JP = {**lr["J"], **trees["J"]}, {**lr["J_paired"], **trees["J_paired"]}
    rows = [("Logistic regression, default (Group 1), 2017--2018", J[TUNED_DEFAULT_LR], JP[TUNED_DEFAULT_LR])]
    rows += [(f"{name[0].upper()}{name[1:]}, 2017--2018", J[name], JP[name]) for _, name in TUNED]
    rows += [("Logistic regression, default (Group 1), 2021--2023", lr["L"]["logistic regression V1, default"],
              lr["L_paired"]["logistic regression V1, default"]),
             ("Logistic regression, tuned, 2021--2023", lr["L"]["logistic regression V1, tuned"],
              lr["L_paired"]["logistic regression V1, tuned"])]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             (r"Comparison model and test set & Macro AUROC of the model & Group 2 minus the model, macro (95\% "
              r"confidence interval) & Diabetes: Group 2 minus the model & Hypertension: Group 2 minus the model & "
              r"Cardiovascular disease: Group 2 minus the model \\"), r"\midrule"]
    for label, score, pair in rows:
        m = pair["macro"]
        lines.append(f"{label} & {score['macro_auroc']:.4f} & {pm(m['difference'], 4)} "
                     f"({pm(m['ci95'][0], 4)}, {pm(m['ci95'][1], 4)}) & {pm(pair['diabetes']['difference'])} & "
                     f"{pm(pair['hypertension']['difference'])} & {pm(pair['cvd']['difference'])} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_tuned.tex", "\n".join(lines) + "\n")


def flow_numbers(put: Any) -> None:
    """Participant flow (reports/participant_flow.json, TRIPOD+AI item 20a)."""
    fl = load("participant_flow.json")["sets"]
    for key, name in (("Train", "Training 2005-2016"), ("Test", "Test 2017-2018")):
        put(f"Flow{key}Adults", f"{fl[name]['adults_20_plus']:,}")
        put(f"Flow{key}Out", f"{fl[name]['left_out_label_undecided']:,}")
        put(f"Flow{key}OutCvd", f"{fl[name]['undecided_by_label']['cvd']:,}")


def group_prevalence_numbers(put: Any) -> None:
    """Unweighted share of training adults with each disease by group (reports/group_prevalence.json, TRIPOD+AI 3c)."""
    gp = load("group_prevalence.json")
    pct = lambda x: f"{100 * x:.1f}\\%"
    eth, inc = gp["ethnicity"], gp["income"]
    put("GpDmBlack", pct(eth["Non-Hispanic Black"]["diabetes"]))
    put("GpDmMex", pct(eth["Mexican American"]["diabetes"]))
    put("GpDmWhite", pct(eth["Non-Hispanic White"]["diabetes"]))
    put("GpHtnBlack", pct(eth["Non-Hispanic Black"]["hypertension"]))
    put("GpHtnWhite", pct(eth["Non-Hispanic White"]["hypertension"]))
    put("GpCvdPoor", pct(inc["below the poverty line (ratio < 1)"]["cvd"]))
    put("GpCvdRich", pct(inc["4 or more times the poverty line"]["cvd"]))


def subgroup_numbers(put: Any) -> None:
    sg = latest("subgroups")["subgroups"]
    diffs = {k: v["difference"] for k, v in sg.items()}
    put("SgMinDiff", pm(min(diffs.values())))
    put("SgMaxDiff", pm(max(diffs.values())))
    put("SgSignif", str(sum(v["ci95"][0] > 0 for v in sg.values())))
    put("SgCount", str(len(sg)))
    y = sg["Age 20-39"]
    put("SgYoungLo", pm(y["ci95"][0]))
    put("SgYoungHi", pm(y["ci95"][1]))
    put("SgYoungCvd", f"{y['cases']['cvd']:,}")
    ages = [sg[k]["macro_auroc_group2"] for k in ("Age 20-39", "Age 40-59", "Age 60 and above")]
    put("SgAgeMin", f3(min(ages)))
    put("SgAgeMax", f3(max(ages)))
    put("SgFemale", f3(sg["Female"]["macro_auroc_group2"]))
    put("SgMale", f3(sg["Male"]["macro_auroc_group2"]))
    eth = [sg[k]["macro_auroc_group2"] for k in SG_ORDER[5:]]
    put("SgEthMin", f3(min(eth)))
    put("SgEthMax", f3(max(eth)))
    put("NTestCvdCases", f"{load('sample_size.json')['available']['Test 2017-18']['cvd']:,}")


def review_numbers(put: Any) -> None:
    """Numbers the outside review asked for, quoted in the KSRCE paper (reports/review_checks_*.json, PSPP output)."""
    rv = review_run()
    ls = rv["label_sources"]["train"]
    put("RvDmKnown", f"{100 * ls['diabetes']['known_share']:.1f}\\%")
    put("RvHtnKnown", f"{100 * ls['hypertension']['known_share']:.1f}\\%")
    put("RvDmUnmeas", f"{100 * ls['diabetes']['negatives_unmeasured_share_of_adults']:.1f}\\%")
    put("RvHtnUnmeas", f"{100 * ls['hypertension']['negatives_unmeasured_share_of_adults']:.1f}\\%")
    put("RvFpgShare", f"{100 * ls['fasting_glucose_measured']:.0f}\\%")
    pdz = rv["per_disease"]
    for key, name in (("diabetes", "Dm"), ("hypertension", "Htn"), ("cvd", "Cvd")):
        dl, dx = pdz[key]["cascade_minus_logistic"], pdz[key]["cascade_minus_independent_xgboost"]
        put(f"Rv{name}LR", pm(dl["difference"]))
        put(f"Rv{name}LRLo", pm(dl["ci95"][0]))
        put(f"Rv{name}LRHi", pm(dl["ci95"][1]))
        put(f"Rv{name}Xgb", pm(dx["difference"]))
        put(f"Rv{name}XgbLo", pm(dx["ci95"][0]))
        put(f"Rv{name}XgbHi", pm(dx["ci95"][1]))
    c = rv["conformal"]
    for key, name in (("original", "Orig"), ("in_use_no_blank_cutoffs_S0", "Use")):
        for t, short in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
            put(f"RvTp{name}{short}", f3(c[key][t]["coverage_true_positives"]))
        put(f"RvDefOne{name}CVD", f"{100 * c[key]['cvd']['true_positives_given_definite_1']:.0f}\\%")
    put("RvEmpty", f"{100 * max(c[k][t]['share_empty'] for k in ('original', 'in_use_no_blank_cutoffs_S0') for t in TARGETS):.0f}\\%")
    es = rv["effective_size"]
    put("RvNeffCvdPos", f"{es['cvd_1']['n_eff']:,.0f}")
    put("RvNCvdPos", f"{es['cvd_1']['n']:,}")
    m = load("metrics.json")["modes"]
    put("RvLeakDM", f"{m['full']['xgboost_cascade']['per_label']['diabetes']['auroc'] - m['strict']['xgboost_cascade']['per_label']['diabetes']['auroc']:.3f}")
    v = load("verifier_catch_v3_ext.json")["groups"]
    put("RvVerInCaught", f"{v['in_scope']['flagged']:,}")
    put("RvVerOutCaught", f"{v['out_of_scope']['flagged']:,}")
    put("RvVerCtrlFlagged", f"{v['control']['flagged']:,}")
    kn = latest("knhanes_K")["results"]["K-pooled"]["calibration_cascade"]["cvd"]
    put("RvKnCvdPred", f"{100 * kn['mean_predicted']:.1f}\\%")
    put("RvKnCvdObs", f"{100 * kn['observed']:.1f}\\%")
    lc = json.loads(Path("reports/untouched_cycle_L_20261219_092455.json").read_text())["results"]["L"]["calibration_cascade_V1"]
    ec = latest("earlier_cycles_ABC")["results"]["A-C"]["calibration_cascade_V1"]
    eces = [r["ece"] for r in (*lc.values(), *ec.values())]
    put("RvExtEceMin", f3(min(eces)))
    put("RvExtEceMax", f3(max(eces)))
    nd = latest("newer_data")["results"]["B_minus_A"]
    put("RvNdLo", pm(nd["ci95"][0]))
    put("RvNdHi", pm(nd["ci95"][1]))
    b = pspp_blocks()
    normal = {r[0]: r for r in b["Tests of Normality"] if len(r) >= 4}
    d = normal["Group 2 minus Group 1"]
    put("PsppDiffW", f"{float(d[1]):.3f}")
    put("PsppDiffSig", f"{float(d[3]):.3f}")
    ts = {r[0]: r[1] for r in b["Test Statistics"] if r}
    put("PsppWilcoxZ", f"{float(ts['Z']):.2f}".replace("-", "$-$"))
    sig = float(ts["Asymp. Sig. (2-tailed)"])
    put("PsppWilcoxSig", "p < 0.001" if sig < 0.001 else f"p = {sig:.3f}")


KS_PUBLISHED_LABELS = {"YU": "Yu et al. (2010): support vector machine, 8 inputs without laboratory tests",
                       "DINH-NOLAB": "Dinh et al. (2019): XGBoost without laboratory inputs",
                       "DINH-LAB": "Dinh et al. (2019): XGBoost with laboratory inputs",
                       "TRI-MTL": "Iqbal (2026): TriScreen multitask network, 31 inputs",
                       "TRI-XGB": "XGBoost on the 31 TriScreen inputs (added for comparison)"}


def table_ks_published() -> None:
    """Table 10 of the KSRCE paper: each published method rebuilt on the data of this study, one row per method and
    disease, with three measured values in every row: the method's AUROC, the AUROC of Group 2 on the same adults, and
    the paired difference (all with 95% confidence intervals). The values the papers reported are in Table 1."""
    run = latest("yardstick")
    res, pairs = run["results"], run["paired"]
    names = {"diabetes": "Diabetes", "cvd": "Cardiovascular disease"}
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             (r"Published method, rebuilt on the data of this study & Disease & AUROC of the method (95\% confidence "
              r"interval) & AUROC of Group 2 on the same adults (95\% confidence interval) & Group 2 minus the method "
              r"(95\% confidence interval) \\"), r"\midrule"]
    for key, _label, _ in YARD_ROWS:
        for d in ("diabetes", "cvd"):
            r = res.get(key, {}).get(d)
            if r is None:
                continue  # Yu et al. (2010) studied diabetes only
            ours, pr = res["OURS"][d], pairs[f"OURS - {key} {d}"]
            lines.append(f"{KS_PUBLISHED_LABELS[key]} & {names[d]} & {f3(r['auroc'])} {ci3(*r['ci95'])} & "
                         f"{f3(ours['auroc'])} {ci3(*ours['ci95'])} & {pm(pr['ours_minus_recipe'])} "
                         f"{ci3(*pr['ci95'], signed=True)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_published.tex", "\n".join(lines) + "\n")


def table_ks_shortcuts() -> None:
    """Table 11 of the KSRCE paper: the shortcut test, with full column names."""
    text = (TABLES / "inflation.tex").read_text(encoding="utf-8")
    old = r"Scenario & Macro AUROC & Diabetes & Hypertension & CVD & Accuracy & Accuracy of always answering ``healthy'' \\"
    new = (r"Scenario & Macro AUROC & Diabetes AUROC & Hypertension AUROC & Cardiovascular disease AUROC & Accuracy & "
           r"Accuracy of answering healthy for everyone \\")
    if old not in text:
        raise SystemExit("inflation.tex header changed")
    text = text.replace(old, new)
    for a, b in (("Honest reference: strict inputs, later-years test",
                  "Honest reference: plain XGBoost, strict inputs, later-years test"),
                 ("Synthetic oversampling before the split",
                  "SMOTE on pooled 2005--2018 data, then a random split")):
        if a not in text:
            raise SystemExit(f"inflation.tex row changed: {a}")
        text = text.replace(a, b)
    write("ks_shortcuts.tex", text)


def table_ks_datasets() -> None:
    tab = load("table1.json")
    def pct(col: str, label: str) -> str:
        return tab[col][label].split("(")[1].rstrip(")")
    rows = []
    for col, name, years, use in (("Training 2005-2016", "Training set", "NHANES 2005--2016 (six cycles)", "Fitting, tuning and calibration"),
                                  ("Test 2017-18", "Test set", "NHANES 2017--2018", "Held-out test; 30 folds for the t-test"),
                                  ("Later set 2021-23", "Later set", "NHANES 2021--2023", "Scored once under fixed rules")):
        prev = " / ".join(pct(col, lab) for lab in ("Diabetes, n (%)", "Hypertension, n (%)", "Cardiovascular disease, n (%)"))
        rows.append((name, years, tab[col]["N"], prev, use))
    for prefix, key, name, years, use in (("earlier_cycles_ABC", "A-C", "Earlier set", "NHANES 1999--2004 (three cycles)",
                                           "Scored once under fixed rules"),
                                          ("knhanes_K", "K-pooled", "Korean set", "KNHANES 2019--2021 and 2024",
                                           "Scored once with a 17-input model; the data cannot be shared")):
        r = latest(prefix)["results"][key]
        prev = " / ".join(f"{100 * r['prevalence'][t]['unweighted']:.1f}" for t, _ in DISEASES)
        rows.append((name, years, f"{r['n']:,}", prev, use))
    lines = [r"\begin{tabular}{lllll}", r"\toprule",
             (r"Set & Survey and years & Number of adults & Share with diabetes / hypertension / cardiovascular disease (\%) & "
              r"Used for \\"), r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_datasets.tex", "\n".join(lines) + "\n")


def params_numbers(put: Any) -> None:
    bp = load("best_params.json")
    put("XgbDepth", str(bp["max_depth"]))
    put("XgbLr", f"{bp['learning_rate']:.3f}")
    put("XgbTrees", str(bp["n_estimators"]))
    put("XgbSub", f"{bp['subsample']:.2f}")
    put("XgbCol", f"{bp['colsample_bytree']:.2f}")
    put("XgbChild", str(bp["min_child_weight"]))


def table_ks_datacollection() -> None:
    r = fold_run()["results"]
    g1, g2 = r["per_fold_macro_auroc"]["Group 1: logistic regression"], r["per_fold_macro_auroc"]["Group 2: cascade (proposed)"]
    lines = [r"\begin{tabular}{cccc}", r"\toprule",
             (r"Part number & Number of adults in the part & Group 1: logistic regression (macro AUROC) & "
              r"Group 2: proposed cascade (macro AUROC) \\"),
             r"\midrule"]
    for i, (a, b, n) in enumerate(zip(g1, g2, r["fold_sizes"], strict=True), 1):
        lines.append(f"{i} & {n} & {a:.4f} & {b:.4f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("ks_datacollection.tex", "\n".join(lines) + "\n")


def lit_count_numbers(put: Any) -> None:
    c = load("literature_counts.json")["counts"]
    put("LitTotal", f"{c['total']:,}")
    put("LitSpringer", str(c["springer_nature"]))
    put("LitElsevier", str(c["elsevier"]))
    put("LitOxford", str(c["oxford"]))
    put("LitFrontiers", str(c["frontiers"]))
    put("LitMdpi", str(c["mdpi"]))
    put("LitWiley", str(c["wiley"]))
    put("LitIeee", str(c["ieee"]))
    put("LitOthers", str(c["others"]))
    r = fold_run()["results"]["per_fold_macro_auroc"]
    put("FtGOneMin", f"{min(r['Group 1: logistic regression']):.4f}")
    put("FtGOneMax", f"{max(r['Group 1: logistic regression']):.4f}")
    put("FtGTwoMin", f"{min(r['Group 2: cascade (proposed)']):.4f}")
    put("FtGTwoMax", f"{max(r['Group 2: cascade (proposed)']):.4f}")


def pspp_numbers(put: Any) -> None:
    """Values printed by GNU PSPP (reports/pspp_ttest_20261224.json, parsed from PSPP's own CSV output)."""
    d = load("pspp_ttest_20261224.json")
    p1, p2 = d["paired_test"]["Pair 1"], d["paired_test"]["Pair 2"]
    put("PsppT", f"{p1['t']:.3f}")
    put("PsppDf", str(p1["df"]))
    put("PsppSig", "p < 0.001" if p1["sig_two_tailed"] < 0.001 else f"p = {p1['sig_two_tailed']:.3f}")
    put("PsppXgbT", f"{p2['t']:.3f}")
    put("PsppXgbLo", pm(p2["ci_lower"], 4))
    put("PsppXgbHi", pm(p2["ci_upper"], 4))
    put("PsppXgbSig", f"{p2['sig_two_tailed']:.3f}")
    put("PsppSwOne", f"{d['shapiro_wilk']['group1']['sig']:.2f}")
    put("PsppSwTwo", f"{d['shapiro_wilk']['group2']['sig']:.2f}")
    corr = {r[0]: r[3] for r in pspp_blocks()["Paired Samples Correlations"][1:]}
    put("PsppROne", pspp_value(corr["Pair 1"]))
    put("PsppRTwo", pspp_value(corr["Pair 2"]))
    infl = latest("inflation_audit")["results"]
    base = infl["S0 honest"]["macro_auroc"]
    for key, name in (("S1 label-defining inputs", "InGainLabel"), ("S4 SMOTE before split", "InGainSmote"),
                      ("ALL shortcuts", "InGainAll")):
        put(name, f"+{infl[key]['macro_auroc'] - base:.3f}")


PSPP_OUTPUT = Path("reports/pspp_output_20261224_181720.csv")


def pspp_blocks() -> dict[str, list[list[str]]]:
    """PSPP's own CSV output (one 'Table: <title>' block per printed table), split into rows of cells."""
    blocks: dict[str, list[list[str]]] = {}
    current: list[list[str]] | None = None
    with PSPP_OUTPUT.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if row and row[0].startswith("Table: "):
                current = blocks.setdefault(row[0][len("Table: "):], [])
            elif row and current is not None:
                current.append(row)
    return blocks


def pspp_value(cell: str) -> str:
    """A PSPP number as printed, with the leading zero PSPP leaves out (.8566 -> 0.8566, -.0007 -> $-$0.0007)."""
    cell = cell.strip()
    if cell.startswith("-."):
        return "$-$0" + cell[1:]
    return "0" + cell if cell.startswith(".") else cell


def pspp_sig(cell: str) -> str:
    return "$<$ 0.001" if float(cell) < 0.001 else pspp_value(cell)


def table_pspp_groupstats() -> None:
    """Table 5: group statistics and Shapiro-Wilk test, every value read from PSPP's CSV output.

    One row per statistic and one column per group, so every statistic can carry its full name."""
    b = pspp_blocks()
    desc = {r[0]: r for r in b["Descriptive Statistics"][1:] if r[0] and r[1] and r[2]}
    # one-variable EXAMINE blocks: label, statistic, df, Sig. (PSPP 2.1.3 mislabels a three-variable EXAMINE)
    normal = {r[0]: (r[1], r[3]) for r in b["Tests of Normality"] if r[0] in desc and len(r) >= 4}
    keys = ("Group 1: logistic regression", "Group 2: proposed cascade", "Independent XGBoost")
    stats = [("Number of parts", lambda k: desc[k][1]),
             ("Mean macro AUROC", lambda k: f"{float(desc[k][2]):.4f}"),
             ("Standard deviation", lambda k: f"{float(desc[k][4]):.4f}"),
             ("Standard error of the mean", lambda k: f"{float(desc[k][3]):.4f}"),
             ("Minimum", lambda k: pspp_value(desc[k][6])),
             ("Maximum", lambda k: pspp_value(desc[k][7])),
             ("Shapiro--Wilk test statistic", lambda k: pspp_value(normal[k][0])),
             ("Shapiro--Wilk significance (p-value)", lambda k: pspp_value(normal[k][1]))]
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             (r"Statistic & Group 1: logistic regression (conventional method) & Group 2: classifier-chain cascade "
              r"(proposed method) & Independent XGBoost (reference) \\"), r"\midrule"]
    lines += [f"{name} & " + " & ".join(get(k) for k in keys) + r" \\" for name, get in stats]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("pspp_groupstats.tex", "\n".join(lines) + "\n")


def table_pspp_ttest() -> None:
    """Table 6: paired-samples t-test and the correlation of each pair, every value read from PSPP's CSV output.

    One row per statistic and one column per pair, so every statistic can carry its full name."""
    b = pspp_blocks()
    test = {r[0]: r for r in b["Paired Samples Test"][3:]}
    corr = {r[0]: r for r in b["Paired Samples Correlations"][1:]}
    pairs = ("Pair 1", "Pair 2")
    stats = [("Mean difference", lambda k: pspp_value(test[k][2])),
             ("Standard deviation of the difference", lambda k: pspp_value(test[k][3])),
             ("Standard error of the difference", lambda k: pspp_value(test[k][4])),
             (r"Lower limit of the 95\% confidence interval", lambda k: pspp_value(test[k][5])),
             (r"Upper limit of the 95\% confidence interval", lambda k: pspp_value(test[k][6])),
             ("t-test statistic", lambda k: pspp_value(test[k][7])),
             ("Degrees of freedom", lambda k: test[k][8]),
             ("Significance, two-tailed (p-value)", lambda k: pspp_sig(test[k][9])),
             ("Correlation of the pair", lambda k: pspp_value(corr[k][3])),
             ("Significance of the correlation (p-value)", lambda k: pspp_sig(corr[k][4]))]
    lines = [r"\begin{tabular}{lcc}", r"\toprule",
             (r"Statistic & Pair 1: Group 2 (proposed method) minus Group 1 (logistic regression) & "
              r"Pair 2: Group 2 (proposed method) minus independent XGBoost \\"), r"\midrule"]
    lines += [f"{name} & " + " & ".join(get(k) for k in pairs) + r" \\" for name, get in stats]
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("pspp_ttest.tex", "\n".join(lines) + "\n")


def pspp_shortcut_data() -> None:
    """scripts/pspp/shortcut_gain.csv: the gain of each shortcut over the honest model, the input of shortcut_chart.sps."""
    res = latest("inflation_audit")["results"]
    base = res["S0 honest"]["macro_auroc"]
    keys = ("S1 label-defining inputs", "S2 consequence inputs", "S3 random split", "S4 SMOTE before split",
            "S5 best of 8 on test", "ALL shortcuts")
    rows = ["Code,Gain"] + [f"{i},{res[k]['macro_auroc'] - base:.4f}" for i, k in enumerate(keys, start=1)]
    Path("scripts/pspp/shortcut_gain.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def numbers() -> None:
    """paper/tables/numbers.tex: one \\newcommand per number the prose quotes, so the text cannot drift from reports/."""
    macros: dict[str, str] = {}

    def put(name: str, value: str) -> None:
        assert name.isalpha(), f"LaTeX macro names must be letters only: {name}"
        macros[name] = value

    def ci(lo_hi: list[float]) -> tuple[str, str]:
        return f3(lo_hi[0]), f3(lo_hi[1])

    metrics = load("metrics.json")
    data = metrics["data"]
    n_rows, n_test = data["rows"], metrics["modes"]["strict"]["xgboost_cascade"]["n"]
    put("NAdults", f"{n_rows:,}")
    put("NTest", f"{n_test:,}")
    put("NTrain", f"{n_rows - n_test:,}")
    for key, name in (("diabetes", "PrevDM"), ("hypertension", "PrevHTN"), ("cvd", "PrevCVD")):
        put(name, f"{100 * data['prevalence'][key]:.2f}\\%")
    for key, name in (("none", "CoNone"), ("one", "CoOne"), ("two", "CoTwo"), ("three", "CoThree")):
        put(name, f"{100 * data['comorbidity_counts'][key] / n_rows:.1f}\\%")
    put("NCoThree", f"{data['comorbidity_counts']['three']:,}")
    put("MissLipid", f"{100 * min(data['missing_fraction'][c] for c in ('LBXGLU', 'LBDLDL', 'LBXTR')):.0f}--"
                     f"{100 * max(data['missing_fraction'][c] for c in ('LBXGLU', 'LBDLDL', 'LBXTR')):.0f}\\%")

    ext_missing = [data["missing_fraction"][c] for c in EXTENDED_FEATURES]
    put("MissExt", f"{100 * min(ext_missing):.0f}--{100 * max(ext_missing):.0f}\\%")

    short = {"logistic_regression": "LR", "random_forest": "RF", "lightgbm": "LGBM", "catboost": "Cat",
             "xgboost_independent": "XGB", "xgboost_cascade": "Casc", "xgboost_boruta_smote": "Boruta",
             "stacking_ensemble": "Stack"}
    for mode, mname in (("strict", "Strict"), ("full", "Full")):
        for key, s in short.items():
            if key in metrics["modes"][mode]:
                put(f"Macro{mname}{s}", f3(metrics["modes"][mode][key]["multilabel"]["macro_auroc"]))
        casc = metrics["modes"][mode]["xgboost_cascade"]
        boot = casc["bootstrap"]
        put(f"Auroc{mname}", f3(casc["multilabel"]["macro_auroc"]))
        put(f"Auroc{mname}Lo", ci(boot["macro_auroc"]["ci"])[0])
        put(f"Auroc{mname}Hi", ci(boot["macro_auroc"]["ci"])[1])
        put(f"FOne{mname}", f3(casc["multilabel"]["macro_f1"]))
        put(f"FOne{mname}Lo", ci(boot["macro_f1"]["ci"])[0])
        put(f"FOne{mname}Hi", ci(boot["macro_f1"]["ci"])[1])
        for t, tn in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
            put(f"{tn}{mname}", f3(casc["per_label"][t]["auroc"]))
            put(f"{tn}{mname}Lo", ci(boot[f"{t}_auroc"]["ci"])[0])
            put(f"{tn}{mname}Hi", ci(boot[f"{t}_auroc"]["ci"])[1])
        card = load(f"model_card_{mode}.json")
        ece = next(m for m in card["metrics"] if m["label"].startswith("Calibration error"))
        put(f"Ece{mname}", f3(ece["value"]))
        put(f"Ece{mname}Lo", ci(ece["ci"])[0])
        put(f"Ece{mname}Hi", ci(ece["ci"])[1])
        conf = load(f"conformal_{mode}.json")
        for t, tn in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
            put(f"Unc{tn}{mname}", f"{100 * conf['uncertain_rate'][t]:.1f}\\%")
            put(f"Cov{tn}{mname}", f3(conf["coverage_per_label"][t]))
            put(f"Size{tn}{mname}", f"{conf['mean_set_size'][t]:.2f}")
        put(f"Joint{mname}", f3(conf["coverage_joint"]))
        put(f"JointTarget{mname}", f"{conf['target_joint_bonferroni']:.2f}")
    put("ConfAlpha", f"{load('conformal_strict.json')['alpha']:.1f}")
    strict_c, full_c = metrics["modes"]["strict"]["xgboost_cascade"], metrics["modes"]["full"]["xgboost_cascade"]
    put("LeakDM", f"{full_c['per_label']['diabetes']['auroc'] - strict_c['per_label']['diabetes']['auroc']:.2f}")
    put("LeakMacro", f"{full_c['multilabel']['macro_auroc'] - strict_c['multilabel']['macro_auroc']:.2f}")

    groups = {g["group"]: g for g in load("model_card_strict.json")["subgroups"]}
    ages = [g for k, g in groups.items() if k.startswith("Age")]
    put("AgeLow", f3(ages[0]["auroc"]))
    put("AgeMid", f3(ages[1]["auroc"]))
    put("AgeHigh", f3(ages[2]["auroc"]))
    put("AurocFemale", f3(groups["Female"]["auroc"]))
    put("AurocMale", f3(groups["Male"]["auroc"]))
    races = [g["auroc"] for k, g in groups.items() if k not in ("Female", "Male") and not k.startswith("Age")]
    put("RaceMin", f3(min(races)))
    put("RaceMax", f3(max(races)))

    abl = load("input_ablation.json")
    abl_arms = list(abl["arms"].values())
    first, last = abl_arms[0], abl_arms[-1]
    put("NInputsCore", str(first["n_inputs"]))  # inputs the CVD head sees in the original set
    put("NInputsAll", str(last["n_inputs"]))
    put("NInputsNew", str(last["n_inputs"] - first["n_inputs"]))
    put("AblBase", f3(first["macro_auroc"]))
    put("AblAll", f3(last["macro_auroc"]))
    put("AblAllLo", ci(last["macro_auroc_ci"])[0])
    put("AblAllHi", ci(last["macro_auroc_ci"])[1])
    put("AblBaseLo", ci(first["macro_auroc_ci"])[0])
    put("AblBaseHi", ci(first["macro_auroc_ci"])[1])
    put("AblGain", f"{last['macro_auroc'] - first['macro_auroc']:.3f}")
    for key, name in (("Family", "Fam"), ("Pulse", "Pulse"), ("chemistry", "Chem"), ("count", "Cbc"), ("Urine", "Acr")):
        arm = next(a for n, a in abl["arms"].items() if key in n)
        put(f"Abl{name}", f"{sgn(arm['macro_auroc'] - first['macro_auroc'])}")
    for t, tn in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
        put(f"Abl{tn}Base", f3(first["per_disease"][t]))
        put(f"Abl{tn}All", f3(last["per_disease"][t]))

    shift = load("conformal_shift.json")["origins"]
    for t, tn in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
        put(f"ShiftPlain{tn}", f3(shift["J"]["plain"]["coverage"][t]))
        put(f"ShiftWeighted{tn}", f3(shift["J"]["weighted"]["coverage"][t]))
    earlier = [c for c in shift if c != "J"]
    for kind, name in (("plain", "Plain"), ("weighted", "Weighted")):
        put(f"ShiftWorst{name}", f3(min(shift[c][kind]["coverage"][t] for c in earlier for t in TARGETS)))
    put("ShiftEss", f"{shift['J']['effective_calibration_size']:,.0f}")
    for t, tn in (("diabetes", "DM"), ("hypertension", "HTN"), ("cvd", "CVD")):
        put(f"ShiftPrevTrain{tn}", f"{100 * shift['J']['prevalence_train'][t]:.1f}\\%")
        put(f"ShiftPrevTest{tn}", f"{100 * shift['J']['prevalence_test'][t]:.1f}\\%")
    put("ShiftAgeTrain", f"{shift['J']['median_age_train']:.0f}")
    put("ShiftAgeTest", f"{shift['J']['median_age_test']:.0f}")
    put("ShiftNCal", f"{shift['J']['n_train']:,}")
    put("ShiftEarlier", ", ".join(f"{CYCLES[c].replace('-', '--')}" for c in earlier))

    paired = load("paired_comparison.json")["comparators"]
    for key, name in (("logistic_regression", "LR"), ("random_forest", "RF"), ("lightgbm", "LGBM"), ("catboost", "Cat"),
                      ("xgboost_independent", "XGB"), ("stacking_ensemble", "Stack")):
        c = paired[key]
        put(f"Pair{name}", f"{sgn(c['difference_cascade_minus_this'])}")
        put(f"Pair{name}Lo", f"{sgn(c['difference_ci95'][0])}")
        put(f"Pair{name}Hi", f"{sgn(c['difference_ci95'][1])}")
    put("PairResamples", f"{load('paired_comparison.json')['resamples']:,}")

    sel = load("input_selection_cv.json")["sets"]
    put("SelFolds", str(sel["original inputs"]["n_cycles"]))
    put("SelGainAll", f"{sgn(sel['all adopted groups']['mean_gain_vs_original'])}")
    put("SelCyclesAll", str(sel["all adopted groups"]["cycles_improved"]))
    for key, name in (("+ family history", "Fam"), ("+ pulse", "Pulse"), ("+ blood chemistry", "Chem"), ("+ blood count", "Cbc"),
                      ("+ urine albumin/creatinine", "Acr"), ("adopted + waist and height", "Waist"),
                      ("adopted + smoking status", "Smoke"), ("adopted + ever told high cholesterol", "Chol")):
        gain = sel[key]["mean_gain_vs_original"] - (0.0 if name in ("Fam", "Pulse", "Chem", "Cbc", "Acr")
                                                    else sel["all adopted groups"]["mean_gain_vs_original"])
        put(f"SelGain{name}", f"{sgn(gain)}")
        put(f"SelCycles{name}", str(sel[key]["cycles_improved"]))

    runs = dict(zip("AB", stability_runs(), strict=True))
    for tag, run in runs.items():
        cfg = run["config"]
        put(f"StabNModel{tag}", f"{cfg['n_model']:,}")
        put(f"StabReps{tag}", str(cfg["replicates"]))
        put(f"StabModels{tag}", str(3 * cfg["replicates"]))
        put(f"StabSig{tag}", str(len(run["metrics_with_p_below_0.05"])))
    cfg = runs["B"]["config"]
    put("StabNMetrics", str(runs["B"]["n_metrics"]))
    put("StabBonf", f"{runs['B']['bonferroni_alpha']:.4f}")
    put("StabNRef", str(runs["B"]["reference"]["explained"]))
    put("StabComplete", f"{runs['B']['reference']['complete_case']:,}")
    put("StabCompletePct", f"{100 * runs['B']['reference']['complete_case'] / runs['B']['reference']['adults']:.0f}")
    put("StabAdultsJ", f"{runs['B']['reference']['adults']:,}")
    put("StabNFeat", str(len(cfg["features"])))
    put("StabPerm", f"{cfg['n_label_permutations']:,}")
    rows = {w: p["rows"] for w, p in runs["B"]["per_window"].items()}
    put("StabRowsMin", f"{min(rows.values()):,}")
    put("StabRowsMax", f"{max(rows.values()):,}")
    aur = [v for r in runs.values() for p in r["per_window"].values() for v in p["auroc_reference_mean"].values()]
    put("StabAurocMin", f"{min(aur):.2f}")
    put("StabAurocMax", f"{max(aur):.2f}")
    shares = [p["mean_cvd_shares"] for p in runs["B"]["per_window"].values()]
    for key, name in (("direct", "Direct"), ("via_diabetes", "ViaDM"), ("via_hypertension", "ViaHTN")):
        vals = [s[key] for s in shares]
        put(f"Share{name}Min", f"{100 * min(vals):.0f}")
        put(f"Share{name}Max", f"{100 * max(vals):.0f}")
    only = runs["B"]["metrics_with_p_below_0.05"]
    put("StabOnlyP", f"{runs['B']['metrics'][only[0]]['p_value']:.3f}" if len(only) == 1 else "n/a")
    if len(only) == 1:
        head, _, kind = only[0].partition("_")
        put("StabOnlyName", f"{STAB_NAMES[head].lower()} {STAB_KIND.get(kind, 'direct/mediated share')}")
    else:
        put("StabOnlyName", "n/a")
    put("StabNNotLarger", str(sum(m["cross_mean"] <= m["within_mean"] for m in runs["B"]["metrics"].values())))
    for tag, run in runs.items():
        put(f"StabBonfSig{tag}", str(sum(m["p_value"] < run["bonferroni_alpha"] for m in run["metrics"].values())))

    ver = final_verifier()
    g = ver["groups"]
    put("VerProbes", f"{ver['n_probes']:,}")
    put("VerAssess", f"{ver['n_assessments']:,}")
    put("VerIn", f"{g['in_scope']['n']:,}")
    put("VerOut", f"{g['out_of_scope']['n']:,}")
    put("VerCtrl", f"{g['control']['n']:,}")
    put("VerCtrlHi", f"{100 * g['control']['ci95'][1]:.2f}\\%")
    put("VerInLo", f"{100 * g['in_scope']['ci95'][0]:.1f}\\%")
    r1 = load("verifier_catch.json")["groups"]
    put("VerOneCatch", f"{100 * r1['in_scope']['catch_rate']:.1f}\\%")
    put("VerOneFP", f"{100 * r1['control']['false_positive_rate']:.0f}\\%")

    base, low, nv = load("note_writer_eval.json"), load("note_writer_eval_low2.json"), load("note_writer_eval_nvidia2.json")
    put("GptMean", f"{base['groq_writer']['latency_s']['mean']:.1f}")
    put("GptPNinetyFive", f"{base['groq_writer']['latency_s']['p95']:.1f}")
    put("GptLowMean", f"{low['groq_writer']['latency_s']['mean']:.1f}")
    put("GptLowPNinetyFive", f"{low['groq_writer']['latency_s']['p95']:.1f}")
    put("NemoMean", f"{nv['groq_writer']['latency_s']['mean']:.1f}")
    put("NemoPNinetyFive", f"{nv['groq_writer']['latency_s']['p95']:.1f}")
    total = sum(w["groq_writer"]["total_claims_checked"] for w in (base, low, nv))
    put("LlmClaims", f"{total:,}")
    put("LlmNotes", str(sum(w["groq_writer"]["successful_notes"] for w in (base, low, nv))))
    put("LlmFlagged", str(sum(w["groq_writer"]["total_claims_flagged"] for w in (base, low, nv))))

    validation_numbers(put)
    baseline_numbers(put)
    missing_numbers(put)
    new_work_numbers(put)
    yardstick_numbers(put)
    fold_numbers(put)
    params_numbers(put)
    lit_count_numbers(put)
    pspp_numbers(put)
    review_numbers(put)
    subgroup_numbers(put)
    flow_numbers(put)
    group_prevalence_numbers(put)
    tuned_numbers(put)

    body = "% Generated by scripts/make_paper_assets.py from reports/*.json. Do not edit by hand.\n"
    body += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    write("numbers.tex", body)


def main() -> None:
    for fn in (table_performance, table_conformal, table_stability, table_verifier_rounds, table_verifier_families,
               table_writers, table_subgroups, table_ablation, table_conformal_shift, table_paired, table_selection,
               table_untouched, table_undiagnosed, table_age_coverage, table_mortality, table_new_inputs, table_earlier, table_net_benefit, table_screening_rank, table_knhanes, table_baselines, table_risk_scores, table_missing, table_screening_model, table_mask_conformal, table_newer_data, table_inflation, table_characteristics, table_yardstick, table_ks_related, table_ks_performance, table_ks_groupstats, table_ks_ttest, table_pspp_groupstats, table_pspp_ttest, pspp_shortcut_data, table_ks_validation, table_ks_datasets, table_ks_datacollection, table_ks_characteristics, table_ks_uncertain, table_ks_perdisease, table_ks_subgroups, table_ks_tuned, table_ks_published, table_ks_shortcuts, fig_ks, numbers, fig_calibration, fig_stability,
               fig_architecture):
        fn()
        print("ok", fn.__name__)


if __name__ == "__main__":
    main()
