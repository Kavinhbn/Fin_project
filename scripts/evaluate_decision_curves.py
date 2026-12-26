"""Decision curves (net benefit) on the 2017-2018 test cycle, for the paper figure that sits beside the accuracy tables.

Analysis only, no model change. The same predictions as the accuracy tables are used: Group 2 = the shipped strict
cascade loaded as it is, Group 1 = logistic regression refitted as in `models/train.py` (no calibration), plus a
logistic regression on age, sex and BMI only (fitted on the training cycles 2005-2016), "treat all" and "treat none".

Net benefit at threshold pt = TP/N - FP/N * pt/(1-pt): flag an adult when the predicted risk is at least pt; a false
alarm is weighted pt/(1-pt) of a true catch. Paired bootstrap (1,000 resamples of the test adults, seed 42) gives
95% intervals for Group 2 minus each other strategy at the reported thresholds. Unweighted (no survey weights).

This was run after the test cycle had already been used for the paper's accuracy results; it describes the same
predictions in a different way and was not used to choose anything.

Usage:
  python scripts/evaluate_decision_curves.py --out reports/decision_curves_<stamp>.json --fig paper/figures/decision_curves.png
  python scripts/evaluate_decision_curves.py --plot-only reports/decision_curves_<stamp>.json --fig <png>   (redraw only)
The report is never overwritten.
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import _bootstrap  # noqa: F401  (repo root on sys.path)
import numpy as np

from common.config import SEED, TARGETS

TEST_CYCLE = "J"
BOOT = 1000
GRID = np.round(np.arange(0.01, 0.801, 0.01), 2)
REPORTED = (0.05, 0.10, 0.20, 0.30)
SIMPLE = ["RIDAGEYR", "SEX_MALE", "BMXBMI"]
STRATEGIES = ("Group 2 (proposed cascade)", "Group 1 (logistic regression)", "Age + sex + BMI")
NAMES = {"diabetes": "Diabetes", "hypertension": "Hypertension", "cvd": "Cardiovascular disease"}


def net_benefit(y: np.ndarray, p: np.ndarray, pt: float) -> float:
    flagged = p >= pt
    n = len(y)
    return float(np.sum(flagged & (y == 1)) / n - np.sum(flagged & (y == 0)) / n * pt / (1 - pt))


def treat_all(y: np.ndarray, pt: float) -> float:
    return float(y.mean() - (1 - y.mean()) * pt / (1 - pt))


def predictions() -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    import joblib

    from data_preprocessing.nhanes import build_dataset
    from models.cascade import IndependentModel
    from models.train import lr_factory

    df = build_dataset()
    train = df[df["CYCLE"] != TEST_CYCLE].reset_index(drop=True)
    test = df[df["CYCLE"] == TEST_CYCLE].reset_index(drop=True)
    ytr, yte = train[list(TARGETS)].astype(int), test[list(TARGETS)].astype(int)
    p2 = joblib.load("models/artifacts/strict/bundle.joblib")["model"].predict_proba(test)
    p1 = IndependentModel(lr_factory, "strict", calibrate=False).fit(train, ytr).predict_proba(test)
    y = {t: yte[t].to_numpy() for t in TARGETS}
    preds: dict[str, dict[str, np.ndarray]] = {}
    for t in TARGETS:
        simple = lr_factory().fit(train[SIMPLE], ytr[t]).predict_proba(test[SIMPLE])[:, 1]
        preds[t] = {STRATEGIES[0]: p2[t].to_numpy(), STRATEGIES[1]: p1[t].to_numpy(), STRATEGIES[2]: simple}
    return y, preds


def analyse(y: dict[str, np.ndarray], preds: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    n = len(next(iter(y.values())))
    draws = [rng.integers(0, n, n) for _ in range(BOOT)]
    out: dict[str, Any] = {}
    for t in TARGETS:
        yt, pr = y[t], preds[t]
        curve = {"threshold": GRID.tolist(), "treat_none": [0.0] * len(GRID),
                 "treat_all": [treat_all(yt, pt) for pt in GRID]}
        curve.update({s: [net_benefit(yt, pr[s], pt) for pt in GRID] for s in STRATEGIES})
        reported = {}
        for pt in REPORTED:
            row: dict[str, Any] = {"treat_all": treat_all(yt, pt)}
            row.update({s: net_benefit(yt, pr[s], pt) for s in STRATEGIES})
            row["share_flagged"] = {s: float(np.mean(pr[s] >= pt)) for s in STRATEGIES}
            g2 = row[STRATEGIES[0]]
            row["tests_avoided_per_100_vs_treat_all_group2"] = 100 * (g2 - row["treat_all"]) / (pt / (1 - pt))
            diffs: dict[str, Any] = {}
            for other in (STRATEGIES[1], STRATEGIES[2], "treat_all", "treat_none"):
                boot = []
                for d in draws:
                    yd = yt[d]
                    base = (treat_all(yd, pt) if other == "treat_all" else 0.0 if other == "treat_none"
                            else net_benefit(yd, pr[other][d], pt))
                    boot.append(net_benefit(yd, pr[STRATEGIES[0]][d], pt) - base)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                point = g2 - (row["treat_all"] if other == "treat_all" else 0.0 if other == "treat_none" else row[other])
                diffs[other] = {"difference": point, "ci95": [float(lo), float(hi)], "interval_above_zero": bool(lo > 0)}
            row["group2_minus"] = diffs
            reported[f"{pt:.2f}"] = row
        out[t] = {"n": len(yt), "cases": int(yt.sum()), "prevalence": float(yt.mean()),
                  "curve": curve, "reported_thresholds": reported}
    return out


def draw(report: dict[str, Any], fig_path: Path, x_max: float = 0.6) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10,
                         "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out"})
    styles = {STRATEGIES[0]: {"color": "black", "lw": 2.0, "ls": "-"},
              STRATEGIES[1]: {"color": "black", "lw": 1.3, "ls": (0, (5, 2.5))},
              STRATEGIES[2]: {"color": "0.45", "lw": 1.3, "ls": (0, (6, 2, 1.5, 2))},
              "treat_all": {"color": "0.45", "lw": 1.3, "ls": (0, (1, 1.6))},
              "treat_none": {"color": "black", "lw": 0.8, "ls": "-"}}
    labels = {**{s: s for s in STRATEGIES}, "treat_all": "Treat all", "treat_none": "Treat none"}
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
    for ax, (letter, t) in zip(axes, zip("abc", TARGETS, strict=True), strict=True):
        res = report["diseases"][t]
        c = res["curve"]
        x = np.array(c["threshold"])
        keep = x <= x_max + 1e-9
        for key in ("treat_none", "treat_all", STRATEGIES[2], STRATEGIES[1], STRATEGIES[0]):
            ax.plot(x[keep], np.array(c[key])[keep], label=labels[key], **styles[key])
        prev = res["prevalence"]
        ax.set_ylim(-0.25 * prev, prev * 1.08)
        ax.set_xlim(0, x_max)
        ax.set_title(f"({letter}) {NAMES[t]}", fontsize=10)
        ax.set_xlabel("Threshold probability")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.88", lw=0.5)
    axes[0].set_ylabel("Net benefit")
    handles, labs = axes[0].get_legend_handles_labels()
    order = [labs.index(labels[k]) for k in (STRATEGIES[0], STRATEGIES[1], STRATEGIES[2], "treat_all", "treat_none")]
    fig.legend([handles[i] for i in order], [labs[i] for i in order], loc="lower center", ncol=3, frameon=False,
               fontsize=9, handlelength=3.2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--fig", type=Path, required=True)
    ap.add_argument("--plot-only", type=Path, help="redraw the figure from an existing report")
    args = ap.parse_args()
    if args.plot_only:
        draw(json.loads(args.plot_only.read_text(encoding="utf-8")), args.fig)
        return
    if args.out is None:
        raise SystemExit("--out is required unless --plot-only is given")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; write a new file")
    y, preds = predictions()
    report = {"run_at": datetime.now(UTC).isoformat(timespec="seconds"), "test_cycle": TEST_CYCLE,
              "bootstrap_resamples": BOOT, "seed": SEED,
              "note": ("unweighted; Group 2 = shipped strict cascade, Group 1 = logistic regression (as in the tables), "
                       "age + sex + BMI = logistic regression on those three inputs fitted on 2005-2016; descriptive, "
                       "run after the test cycle was already used, not used to choose anything"),
              "diseases": analyse(y, preds)}
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    draw(report, args.fig)
    for t in TARGETS:
        r = report["diseases"][t]
        print(f"{t}: n={r['n']} cases={r['cases']} prevalence={r['prevalence']:.3f}")
        for pt, row in r["reported_thresholds"].items():
            d1 = row["group2_minus"][STRATEGIES[1]]
            d3 = row["group2_minus"][STRATEGIES[2]]
            da = row["group2_minus"]["treat_all"]
            print(f"  pt={pt}: G2 {row[STRATEGIES[0]]:.4f}  G1 {row[STRATEGIES[1]]:.4f}  simple {row[STRATEGIES[2]]:.4f}"
                  f"  all {row['treat_all']:.4f} | G2-G1 {d1['difference']:+.4f} {d1['ci95']}"
                  f" | G2-simple {d3['difference']:+.4f} {d3['ci95']} | G2-all {da['difference']:+.4f} {da['ci95']}")


if __name__ == "__main__":
    main()
