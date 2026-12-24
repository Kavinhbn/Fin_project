"""Build paper/references.bib from Crossref records, and refuse entries that do not match.

Every DOI below is looked up on Crossref; the registered first author, year and a title fragment
must match what the paper claims, otherwise the entry is NOT written (and the script says so).
Four widely cited papers have no DOI (NeurIPS / JMLR) and are written by hand, marked `manual`.
Only DOIs are sent to Crossref. Usage: .venv\\Scripts\\python scripts\\build_paper_references.py
Besides the BibTeX file (rewritten only if it already exists, or with --bib) it writes paper/references.json (full author lists, print year), which
scripts/build_paper_docx.py turns into the Chicago author-date reference list of the Word version.
"""
from __future__ import annotations

import html
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, cast

import _bootstrap  # noqa: F401  (repo root on sys.path)

OUT = Path("paper/references.bib")
OUT_JSON = Path("paper/references.json")

# key -> (doi, expected first-author family name, accepted years, expected title fragment)
DOIS: dict[str, tuple[str, str, tuple[int, ...], str]] = {
    "liu2024ehr": ("10.1093/ehjdh/ztae080", "Liu", (2024,), "cardiovascular disease risk using electronic health records"),
    "paula2022multimorbidity": ("10.1371/journal.pone.0275619", "Polessa Paula", (2022,), "multimorbidity prediction"),
    "tsai2025multitask": ("10.1038/s41598-025-99554-z", "Tsai", (2025,), "Multitask learning multimodal network"),
    "islam2023hypertension": ("10.1371/journal.pone.0289613", "Islam", (2023,), "risk of hypertension using machine learning"),
    "read2011chains": ("10.1007/s10994-011-5256-5", "Read", (2011,), "Classifier chains for multi-label classification"),
    "gong2025ses": ("10.3389/fpubh.2025.1586091", "Gong", (2025,), "Socioeconomic status and lifestyle"),
    "papangelou2025conformal": ("10.3389/fbinf.2025.1507448", "Papangelou", (2025,), "conformal prediction"),
    "kodji2026prs": ("10.1371/journal.pcbi.1014670", "Kodji", (2026,), "polygenic risk score"),
    "shah2025hybrid": ("10.1038/s41598-025-01650-7", "Shah", (2025,), "hybrid ensemble learning"),
    "asgari2025hallucination": ("10.1038/s41746-025-01670-7", "Asgari", (2025,), "hallucination rates of LLMs"),
    "grolleau2026summaries": ("10.1001/jamanetworkopen.2026.16556", "Grolleau", (2026,), "AI-Generated Hospital Course Summaries"),
    "chen2016xgboost": ("10.1145/2939672.2939785", "Chen", (2016,), "XGBoost"),
    "angelopoulos2023conformal": ("10.1561/2200000101", "Angelopoulos", (2022, 2023), "Conformal Prediction"),
    "vovk2005book": ("10.1007/b106715", "Vovk", (2005,), "Algorithmic Learning in a Random World"),
    "vovk2015cross": ("10.1007/s10472-013-9368-4", "Vovk", (2013, 2015), "Cross-conformal predictors"),
    "zadrozny2002isotonic": ("10.1145/775047.775151", "Zadrozny", (2002,), "Transforming classifier scores"),
    "akiba2019optuna": ("10.1145/3292500.3330701", "Akiba", (2019,), "Optuna"),
    "kursa2010boruta": ("10.18637/jss.v036.i11", "Kursa", (2010,), "Boruta"),
    "chawla2002smote": ("10.1613/jair.953", "Chawla", (2002,), "SMOTE"),
    "lundberg2020trees": ("10.1038/s42256-019-0138-9", "Lundberg", (2020,), "explainable AI for trees"),
    "vickers2006decision": ("10.1177/0272989X06295361", "Vickers", (2006,), "Decision curve analysis"),
    "kweon2014knhanes": ("10.1093/ije/dyt228", "Kweon", (2014,), "Korea National Health and Nutrition Examination Survey"),
    "dinh2019data": ("10.1186/s12911-019-0918-5", "Dinh", (2019,), "predicting diabetes and cardiovascular disease with machine learning"),
    "goff2014pce": ("10.1161/01.cir.0000437741.48606.98", "Goff", (2014,), "Assessment of Cardiovascular Risk"),
    "dagostino2008framingham": ("10.1161/CIRCULATIONAHA.107.699579", "Agostino", (2008,), "General Cardiovascular Risk Profile"),
    "arik2021tabnet": ("10.1609/aaai.v35i8.16826", "Arik", (2021,), "TabNet"),
    "yoo2025medwacs": ("10.1093/eurpub/ckaf161.213", "Yoo", (2025,), "prediabetes and diabetes detection"),
    "collins2024tripodai": ("10.1136/bmj-2023-078378", "Collins", (2024,), "TRIPOD+AI statement"),
    "moons2025probastai": ("10.1136/bmj-2024-082505", "Moons", (2025,), "PROBAST+AI"),
    "riley2020samplesize": ("10.1136/bmj.m441", "Riley", (2020,), "sample size required for developing a clinical prediction model"),
    "navarro2021bias": ("10.1136/bmj.n2281", "Andaur Navarro", (2021,), "Risk of bias in studies on prediction models"),
    "goorbergh2022imbalance": ("10.1093/jamia/ocac093", "van den Goorbergh", (2022,), "harm of class imbalance corrections"),
    "iqbal2026triscreen": ("10.3390/diseases14120481", "Iqbal", (2026,), "Interpretable Multitask Machine Learning"),
    "yu2010svm": ("10.1186/1472-6947-10-16", "Yu", (2010,), "support vector machine modeling"),
    "virtanen2020scipy": ("10.1038/s41592-019-0686-2", "Virtanen", (2020,), "SciPy 1.0"),
    "yoo2026medwacs": ("10.1016/j.jclinepi.2026.112266", "Yoo", (2026,), "prediabetes and diabetes detection"),
}

# Crossref's record for this book lists no authors (the check below used to let an empty author through).
# Authors taken from the book's title page; re-check before submission.
AUTHOR_OVERRIDE: dict[str, list[dict[str, str]]] = {
    "vovk2005book": [{"family": "Vovk", "given": "Vladimir"}, {"family": "Gammerman", "given": "Alex"},
                     {"family": "Shafer", "given": "Glenn"}],
}

MANUAL = r"""
% --- manual entries (no DOI); details checked by hand, re-check before submission -------------
@inproceedings{lundberg2017shap,
  author    = {Lundberg, Scott M. and Lee, Su-In},
  title     = {A Unified Approach to Interpreting Model Predictions},
  booktitle = {Advances in Neural Information Processing Systems 30 (NeurIPS)},
  year      = {2017},
  note      = {manual entry: no DOI}
}

@inproceedings{ke2017lightgbm,
  author    = {Ke, Guolin and Meng, Qi and Finley, Thomas and Wang, Taifeng and Chen, Wei and Ma, Weidong and Ye, Qiwei and Liu, Tie-Yan},
  title     = {{LightGBM}: A Highly Efficient Gradient Boosting Decision Tree},
  booktitle = {Advances in Neural Information Processing Systems 30 (NeurIPS)},
  year      = {2017},
  note      = {manual entry: no DOI}
}

@inproceedings{prokhorenkova2018catboost,
  author    = {Prokhorenkova, Liudmila and Gusev, Gleb and Vorobev, Aleksandr and Dorogush, Anna Veronika and Gulin, Andrey},
  title     = {{CatBoost}: Unbiased Boosting with Categorical Features},
  booktitle = {Advances in Neural Information Processing Systems 31 (NeurIPS)},
  year      = {2018},
  note      = {manual entry: no DOI}
}

@article{singal2024axiomatic,
  author  = {Singal, Raghav and Michailidis, George},
  title   = {Axiomatic Effect Propagation in Structural Causal Models},
  journal = {Journal of Machine Learning Research},
  volume  = {25},
  number  = {52},
  pages   = {1--71},
  year    = {2024},
  note    = {manual entry: JMLR does not register DOIs with Crossref; title, authors, volume and year confirmed on jmlr.org}
}

@inproceedings{tibshirani2019shift,
  author    = {Tibshirani, Ryan J. and Barber, Rina Foygel and Candes, Emmanuel J. and Ramdas, Aaditya},
  title     = {Conformal Prediction Under Covariate Shift},
  booktitle = {Advances in Neural Information Processing Systems 32 (NeurIPS)},
  year      = {2019},
  note      = {manual entry: no DOI}
}

@inproceedings{zaffran2023missing,
  author    = {Zaffran, Margaux and Dieuleveut, Aymeric and Josse, Julie and Romano, Yaniv},
  title     = {Conformal Prediction with Missing Values},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  year      = {2023},
  url       = {https://arxiv.org/abs/2306.02732},
  note      = {manual entry: no DOI; title, authors and venue confirmed on arxiv.org}
}

@misc{hossain2026cardiometa,
  author       = {Hossain, S M Asif and Shayoni, Ruksat Khan and Mridha, M. F. and Shin, Jungpil},
  title        = {{CardioMeta}: Calibrated Multi-Task Prediction of Diabetes, Hypertension, and Cardiovascular Disease Across Population and {EHR} Data},
  howpublished = {arXiv preprint 2607.15721},
  year         = {2026},
  url          = {https://arxiv.org/abs/2607.15721},
  note         = {manual entry: preprint, not peer reviewed; title, authors and date confirmed on arxiv.org, full text read}
}

@misc{holzmuller2024realmlp,
  author       = {Holzm{\"u}ller, David and Grinsztajn, L{\'e}o and Steinwart, Ingo},
  title        = {Better by Default: Strong Pre-Tuned {MLPs} and Boosted Trees on Tabular Data},
  howpublished = {arXiv preprint 2407.04491},
  year         = {2024},
  url          = {https://arxiv.org/abs/2407.04491},
  note         = {manual entry: preprint; title, authors and date confirmed on arxiv.org}
}

@misc{huang2020tabtransformer,
  author       = {Huang, Xin and Khetan, Ashish and Cvitkovic, Milan and Karnin, Zohar},
  title        = {{TabTransformer}: Tabular Data Modeling Using Contextual Embeddings},
  howpublished = {arXiv preprint 2012.06678},
  year         = {2020},
  url          = {https://arxiv.org/abs/2012.06678},
  note         = {manual entry: preprint; title, authors and date confirmed on arxiv.org}
}

@misc{pspp2026,
  author       = {{Free Software Foundation}},
  title        = {{GNU PSPP}: Statistical Analysis of Sampled Data, Version 2.1.3},
  howpublished = {GNU Project},
  year         = {2026},
  url          = {https://www.gnu.org/software/pspp/},
  note         = {manual entry: version 2.1.3-gb528b5 used for the paired-samples t-test}
}

@misc{nhanes,
  author       = {{National Center for Health Statistics}},
  title        = {National Health and Nutrition Examination Survey ({NHANES})},
  howpublished = {Centers for Disease Control and Prevention},
  url          = {https://www.cdc.gov/nchs/nhanes/},
  note         = {manual entry: accessed for the 2005--2018 public-use files}
}
"""

DASHES = {"‐": "-", "‑": "-", "‒": "-", "–": "--", "—": "---", "‘": "'", "’": "'",
          "“": "``", "”": "''", " ": " ", "−": "-", " ": " ", " ": " "}


# Letters that appear in the author names / titles of the references (BibTeX + IEEEtran handles
# accent macros, not raw UTF-8). tex() raises on any other non-ASCII character instead of guessing.
ACCENTS = {"ñ": r"{\~n}", "ç": r"{\c{c}}", "®": r"{\textregistered}", "Ö": r'{\"O}'}


def tex(text: str) -> str:
    """Crossref text -> safe BibTeX: unescape HTML, drop tags, fix dashes/quotes, escape specials."""
    text = re.sub(r"<[^>]+>", "", html.unescape(text))
    for src, dst in {**DASHES, **ACCENTS}.items():
        text = text.replace(src, dst)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"(?<!\\)([&%#_])", r"\\\1", text)
    leftover = sorted({c for c in text if ord(c) > 127})
    if leftover:
        raise ValueError(f"non-ASCII characters {leftover} in {text[:60]!r}: add them to ACCENTS")
    return text


def fetch(doi: str) -> dict[str, Any] | None:
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/()")
    req = urllib.request.Request(url, headers={"User-Agent": "reference-builder/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return cast("dict[str, Any]", json.load(r)["message"])
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as e:
        print(f"  lookup failed for {doi}: {e}")
        return None


def people_of(key: str, msg: dict) -> list[dict[str, str]]:
    return AUTHOR_OVERRIDE.get(key) or msg.get("author") or []


def authors(msg: dict, key: str = "") -> str:
    people = people_of(key, msg)
    names = [f"{a.get('family', a.get('name', ''))}, {a.get('given', '')}".rstrip(", ") for a in people[:6]]
    if len(people) > 6:
        names.append("others")
    return " and ".join(tex(n) for n in names)


def pick_year(msg: dict, years: tuple[int, ...]) -> int | None:
    for field in ("published-print", "issued"):
        year = (msg.get(field, {}).get("date-parts") or [[None]])[0][0]
        if year in years:
            return cast("int", year)
    return (msg.get("issued", {}).get("date-parts") or [[None]])[0][0]


def entry(key: str, doi: str, msg: dict, year: int | None) -> str:
    kind = msg.get("type", "")
    title = (msg.get("title") or [""])[0]
    if msg.get("subtitle"):  # ACM records keep e.g. "XGBoost" and "A Scalable Tree Boosting System" apart
        title = f"{title}: {msg['subtitle'][0]}"
    title = tex(title)
    venue = tex((msg.get("container-title") or [""])[0])
    fields = [f"  author = {{{authors(msg, key)}}}", f"  title = {{{{{title}}}}}"]
    if kind == "journal-article":
        etype = "article"
        fields.append(f"  journal = {{{venue}}}")
        for k, src in (("volume", "volume"), ("number", "issue")):
            if msg.get(src):
                fields.append(f"  {k} = {{{tex(str(msg[src]))}}}")
        pages = msg.get("page") or msg.get("article-number")
        if pages:
            fields.append(f"  pages = {{{tex(str(pages)).replace('-', '--') if '--' not in str(pages) else tex(str(pages))}}}")
    elif kind in ("proceedings-article", "book-chapter"):
        etype = "inproceedings"
        fields.append(f"  booktitle = {{{venue}}}")
        if msg.get("page"):
            fields.append(f"  pages = {{{tex(str(msg['page']))}}}")
    else:  # book / monograph
        etype = "book"
        if msg.get("publisher"):
            fields.append(f"  publisher = {{{tex(msg['publisher'])}}}")
    fields += [f"  year = {{{year}}}", f"  doi = {{{doi}}}"]
    return f"@{etype}{{{key},\n" + ",\n".join(fields) + "\n}\n"


def record(key: str, doi: str, msg: dict, year: int | None) -> dict[str, Any]:
    """Structured copy of a verified Crossref record (UTF-8, full author list) for the Word reference list."""
    kind = {"journal-article": "article", "proceedings-article": "inproceedings", "book-chapter": "inproceedings"}.get(
        msg.get("type", ""), "book")
    title = html.unescape(re.sub(r"<[^>]+>", "", (msg.get("title") or [""])[0]))
    if msg.get("subtitle"):
        title = f"{title}: {html.unescape(msg['subtitle'][0])}"
    return {
        "key": key, "kind": kind, "year": year, "title": re.sub(r"\s+", " ", title).strip(), "doi": doi,
        "authors": [{"family": a.get("family", a.get("name", "")), "given": a.get("given", "")}
                    for a in people_of(key, msg)],
        "venue": html.unescape((msg.get("container-title") or [""])[0]), "volume": msg.get("volume", ""),
        "issue": str(msg.get("issue", "")).replace("_suppl_", " Suppl ").replace("_", " "), "pages": str(msg.get("page") or msg.get("article-number") or ""),
        "publisher": msg.get("publisher", "") if kind == "book" else "",
    }


# Fields that Crossref leaves empty for some journals (BMJ gives no volume, the AHA supplement no pages), filled from
# the PubMed record of the same DOI (NCBI E-utilities esummary, checked 2026-12-24; PMID in the comment).
PUBMED_FILL: dict[str, dict[str, str]] = {
    "navarro2021bias": {"volume": "375"},  # PMID 34670780: BMJ 2021;375:n2281
    "riley2020samplesize": {"volume": "368"},  # PMID 32188600: BMJ 2020;368:m441
    "goff2014pce": {"pages": "S49-S73"},  # PMID 24222018: Circulation 2014;129(25 Suppl 2):S49-73
}


# Keep in sync with MANUAL above (same five references, same facts).
MANUAL_JSON: list[dict[str, Any]] = [
    {"key": "lundberg2017shap", "kind": "inproceedings", "year": 2017, "title": "A Unified Approach to Interpreting Model Predictions",
     "authors": [{"family": "Lundberg", "given": "Scott M."}, {"family": "Lee", "given": "Su-In"}],
     "venue": "Advances in Neural Information Processing Systems 30 (NeurIPS)", "url": "https://arxiv.org/abs/1705.07874"},
    {"key": "ke2017lightgbm", "kind": "inproceedings", "year": 2017, "title": "LightGBM: A Highly Efficient Gradient Boosting Decision Tree",
     "authors": [{"family": f, "given": g} for f, g in (("Ke", "Guolin"), ("Meng", "Qi"), ("Finley", "Thomas"), ("Wang", "Taifeng"),
                                                        ("Chen", "Wei"), ("Ma", "Weidong"), ("Ye", "Qiwei"), ("Liu", "Tie-Yan"))],
     "venue": "Advances in Neural Information Processing Systems 30 (NeurIPS)"},
    {"key": "prokhorenkova2018catboost", "kind": "inproceedings", "year": 2018,
     "title": "CatBoost: Unbiased Boosting with Categorical Features",
     "authors": [{"family": f, "given": g} for f, g in (("Prokhorenkova", "Liudmila"), ("Gusev", "Gleb"), ("Vorobev", "Aleksandr"),
                                                        ("Dorogush", "Anna Veronika"), ("Gulin", "Andrey"))],
     "venue": "Advances in Neural Information Processing Systems 31 (NeurIPS)"},
    {"key": "singal2024axiomatic", "kind": "article", "year": 2024, "title": "Axiomatic Effect Propagation in Structural Causal Models",
     "authors": [{"family": "Singal", "given": "Raghav"}, {"family": "Michailidis", "given": "George"}],
     "venue": "Journal of Machine Learning Research", "volume": "25", "issue": "52", "pages": "1-71"},
    {"key": "tibshirani2019shift", "kind": "inproceedings", "year": 2019, "title": "Conformal Prediction Under Covariate Shift",
     "authors": [{"family": f, "given": g} for f, g in (("Tibshirani", "Ryan J."), ("Barber", "Rina Foygel"),
                                                        ("Candes", "Emmanuel J."), ("Ramdas", "Aaditya"))],
     "venue": "Advances in Neural Information Processing Systems 32 (NeurIPS)", "url": "https://arxiv.org/abs/1904.06019"},
    {"key": "zaffran2023missing", "kind": "inproceedings", "year": 2023, "title": "Conformal Prediction with Missing Values",
     "authors": [{"family": f, "given": g} for f, g in (("Zaffran", "Margaux"), ("Dieuleveut", "Aymeric"), ("Josse", "Julie"),
                                                        ("Romano", "Yaniv"))],
     "venue": "Proceedings of the 40th International Conference on Machine Learning (ICML)", "url": "https://arxiv.org/abs/2306.02732"},
    {"key": "hossain2026cardiometa", "kind": "web", "year": 2026,
     "title": "CardioMeta: Calibrated Multi-Task Prediction of Diabetes, Hypertension, and Cardiovascular Disease Across Population and EHR Data",
     "authors": [{"family": f, "given": g} for f, g in (("Hossain", "S M Asif"), ("Shayoni", "Ruksat Khan"), ("Mridha", "M. F."),
                                                        ("Shin", "Jungpil"))],
     "venue": "arXiv preprint 2607.15721 (not peer reviewed)", "url": "https://arxiv.org/abs/2607.15721"},
    {"key": "holzmuller2024realmlp", "kind": "web", "year": 2024,
     "title": "Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data",
     "authors": [{"family": f, "given": g} for f, g in (("Holzm\u00fcller", "David"), ("Grinsztajn", "L\u00e9o"), ("Steinwart", "Ingo"))],
     "venue": "arXiv preprint 2407.04491", "url": "https://arxiv.org/abs/2407.04491"},
    {"key": "huang2020tabtransformer", "kind": "web", "year": 2020,
     "title": "TabTransformer: Tabular Data Modeling Using Contextual Embeddings",
     "authors": [{"family": f, "given": g} for f, g in (("Huang", "Xin"), ("Khetan", "Ashish"), ("Cvitkovic", "Milan"), ("Karnin", "Zohar"))],
     "venue": "arXiv preprint 2012.06678", "url": "https://arxiv.org/abs/2012.06678"},
    {"key": "pspp2026", "kind": "web", "year": 2026, "title": "GNU PSPP: Statistical Analysis of Sampled Data, Version 2.1.3",
     "authors": [{"family": "Free Software Foundation", "given": ""}], "venue": "GNU Project",
     "url": "https://www.gnu.org/software/pspp/"},
    {"key": "nhanes", "kind": "web", "year": None, "title": "National Health and Nutrition Examination Survey (NHANES)",
     "authors": [{"family": "National Center for Health Statistics", "given": ""}],
     "venue": "Centers for Disease Control and Prevention", "url": "https://www.cdc.gov/nchs/nhanes/"},
]


def main() -> None:
    cast(io.TextIOWrapper, sys.stdout).reconfigure(encoding="utf-8")
    blocks: list[str] = []
    records: list[dict[str, Any]] = []
    rejected: list[tuple[str, str]] = []
    for key, (doi, family, years, fragment) in DOIS.items():
        msg = fetch(doi)
        if msg is None:
            rejected.append((key, "lookup failed"))
            continue
        first = ((people_of(key, msg) or [{}])[0].get("family", "")).lower()
        year = pick_year(msg, years)
        title = (msg.get("title") or [""])[0]
        problems = []
        if not first:
            problems.append("Crossref lists no author and no AUTHOR_OVERRIDE is set")
        elif family.lower() not in first and first not in family.lower():
            problems.append(f"first author {first!r} != {family!r}")
        if year not in years:
            problems.append(f"year {year} not in {years}")
        if fragment.lower() not in html.unescape(title).lower():
            problems.append(f"title lacks {fragment!r}: {title[:80]!r}")
        if problems:
            rejected.append((key, "; ".join(problems)))
            print(f"REJECT {key} ({doi}): {'; '.join(problems)}")
            continue
        blocks.append(entry(key, doi, msg, year))
        rec = record(key, doi, msg, year)
        for field, value in PUBMED_FILL.get(key, {}).items():
            if not rec.get(field):
                rec[field] = value
        records.append(rec)
        print(f"ok     {key:28s} {family} {year} | {title[:70]}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    header = "% Generated by scripts/build_paper_references.py from Crossref records that matched the\n% expected first author / year / title. Do not edit by hand; edit the script.\n\n"
    text = header + "\n".join(blocks) + "\n" + MANUAL
    leftovers = sorted({c for c in text if ord(c) > 255})
    if OUT.exists() or "--bib" in sys.argv:  # the Word paper only needs the JSON; do not resurrect a deleted .bib
        OUT.write_text(text, encoding="utf-8")
    OUT_JSON.write_text(json.dumps(records + MANUAL_JSON, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT_JSON}" + (f" and {OUT}" if OUT.exists() else "") + f": {len(blocks)} verified entries + {len(MANUAL_JSON)} manual; rejected: {rejected or 'none'}")
    if leftovers:
        print("WARNING characters beyond Latin-1 remain (may break pdflatex):", leftovers)


if __name__ == "__main__":
    main()
