"""Structural check of paper/main.tex for a machine that cannot compile LaTeX.

It catches what a first compile on Overleaf would catch: undefined macros (a typo in a number macro
would otherwise print as an error), unresolved references and citations, missing included files,
unbalanced braces or environments, and non-ASCII characters. It does NOT check layout, page count
or whether the prose is right. Usage: .venv\\Scripts\\python scripts\\check_paper.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

PAPER = Path("paper")
MAIN = PAPER / "main.tex"

# Commands the paper uses that LaTeX / IEEEtran / the loaded packages define.
KNOWN = {
    "documentclass", "usepackage", "usetikzlibrary", "input", "newcommand", "begin", "end", "title", "author",
    "maketitle", "section", "subsection", "emph", "cite", "ref", "label", "caption", "centering", "footnotesize",
    "includegraphics", "columnwidth", "textwidth", "texttt", "url", "color", "bibliographystyle", "bibliography",
    "toprule", "midrule", "bottomrule", "item", "node", "draw", "IEEEauthorblockN", "IEEEauthorblockA",
    "scriptsize", "textregistered", "leq", "geq", "rightarrow", "lceil", "rceil", "alpha", "ldots", "left", "right",
    "pm", "times", "cdot", "approx", "sim", "mathrm", "text", "textit", "textbf", "quad", "hline", "multicolumn",
    "cmidrule", "textendash", "ge", "le", "in", "mid", "ll", "gg", "cap", "adjustbox",
}
KNOWN_ENVS = {"document", "abstract", "IEEEkeywords", "enumerate", "figure", "figure*", "table", "table*",
              "tikzpicture", "adjustbox", "itemize"}


def strip_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def main() -> int:
    problems: list[str] = []
    notes: list[str] = []
    raw = MAIN.read_text(encoding="utf-8")
    text = strip_comments(raw)

    # non-ASCII anywhere in the sources the paper loads
    sources = [MAIN, PAPER / "references.bib", *sorted((PAPER / "tables").glob("*.tex"))]
    for path in sources:
        bad = sorted({c for c in path.read_text(encoding="utf-8") if ord(c) > 127})
        if bad:
            problems.append(f"{path}: non-ASCII characters {[hex(ord(c)) for c in bad]}")

    # included files
    for m in re.finditer(r"\\input\{([^}]+)\}", text):
        target = PAPER / m.group(1)
        if not (target.exists() or target.with_suffix(".tex").exists()):
            problems.append(f"\\input target missing: {target}")
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
        if not (PAPER / m.group(1)).exists():
            problems.append(f"figure missing: {PAPER / m.group(1)}")

    # citations
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib))
    cited: set[str] = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", text):
        cited.update(k.strip() for k in m.group(1).split(","))
    problems += [f"\\cite key not in references.bib: {k}" for k in sorted(cited - bib_keys)]
    if bib_keys - cited:
        notes.append(f"in references.bib but never cited (not printed): {sorted(bib_keys - cited)}")

    # labels and refs
    labels = re.findall(r"\\label\{([^}]+)\}", text)
    dupes = sorted({x for x in labels if labels.count(x) > 1})
    problems += [f"duplicate label: {x}" for x in dupes]
    refs = set(re.findall(r"\\ref\{([^}]+)\}", text))
    problems += [f"\\ref to undefined label: {x}" for x in sorted(refs - set(labels))]
    notes += [f"label never referenced: {x}" for x in sorted(set(labels) - refs)]

    # braces
    depth = 0
    for i, ch in enumerate(re.sub(r"\\[{}]", "", text)):
        depth += (ch == "{") - (ch == "}")
        if depth < 0:
            problems.append(f"unbalanced '}}' near character {i}")
            break
    if depth > 0:
        problems.append(f"{depth} unclosed '{{'")

    # environments
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, env = m.groups()
        if env not in KNOWN_ENVS:
            notes.append(f"unusual environment (check it exists): {env}")
        if kind == "begin":
            stack.append(env)
        elif not stack or stack.pop() != env:
            problems.append(f"\\end{{{env}}} does not match the open environment")
    if stack:
        problems.append(f"environments never closed: {stack}")

    # macros: every control word is standard, defined here, or a generated number macro
    numbers = (PAPER / "tables" / "numbers.tex").read_text(encoding="utf-8")
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", numbers)) | set(
        re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", text))
    used = set(re.findall(r"\\([A-Za-z]+)", text.replace("\\\\", " ")))  # drop line breaks (\\\\) first
    unknown = sorted(c for c in used if c not in KNOWN and c not in defined)
    problems += [f"unknown or undefined command: \\{c}" for c in unknown]
    unused = sorted(d for d in defined if d not in used and d != "todo")
    if unused:
        notes.append(f"{len(unused)} generated macros are not used in the text: {unused}")

    todos = len(re.findall(r"\\todo\{", text))
    notes.append(f"{todos} TODO markers remain (they print in red)")

    for n in notes:
        print("note:", n)
    for p in problems:
        print("PROBLEM:", p)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
