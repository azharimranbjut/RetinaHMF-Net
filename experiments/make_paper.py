"""Bring the tables and figures of the last run into paper/, check the LaTeX sources, and build the PDF files.

    python -I run.py experiments.make_paper          # tables, figures and checks
    python -I run.py experiments.make_paper --pdf    # also the folder submission/ with both PDF files

The check needs no LaTeX installation. It finds what usually breaks a build: unbalanced braces and environments,
missing files, references without a label, and citations without an entry. The PDF files need pdflatex and bibtex,
for example from MiKTeX or TeX Live. The submission system of Elsevier accepts no subfolders, so submission/ holds
the same sources in one flat folder.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from experiments.make_figures import FIGURES
from utils.config import ROOT, config_from_args, resolve

PAPER = ROOT / "paper"
DOCUMENTS = ("main.tex", "supplement.tex")
SUPPLEMENT, NUMBERS = "sections/07_supplement.tex", "sections/08_supplement_numbers.tex"
TOO_LARGE = 5.0  # points; what sticks out by less cannot be seen
INPUT = re.compile(r"\\input\{([^}]+)\}")


def without_comments(text: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", text)


def input_file(folder: Path, name: str) -> Path:
    return folder / (name if name.endswith(".tex") else name + ".tex")


def sources(path: Path, folder: Path) -> dict[Path, str]:
    """The file and everything it inputs, without comments; missing files map to None."""
    text = without_comments(path.read_text(encoding="utf-8"))
    found = {path: text}
    for child in (input_file(folder, name) for name in INPUT.findall(text)):
        found |= sources(child, folder) if child.exists() else {child: None}
    return found


def copy_results(results: Path, paper: Path) -> list[str]:
    """Refresh tables/ and figures/ and return the names of all tables. Generated files that no longer exist are removed."""
    for kind, pattern in (("tables", "*.tex"), ("figures", "*.pdf")):
        target = paper / kind
        target.mkdir(parents=True, exist_ok=True)
        for file in sorted((results / kind).glob(pattern)):
            shutil.copy2(file, target / file.name)
    names = sorted(p.stem for p in (results / "tables").glob("*.tex"))
    for old in (paper / "tables").glob("[0-9]*.tex"):
        if old.stem not in names:
            old.unlink()
    for name in FIGURES:
        if not (results / "figures" / f"{name}.pdf").exists():
            (paper / "figures" / f"{name}.pdf").unlink(missing_ok=True)
    return names


def in_place(path: Path, folder: Path) -> str:
    """The file with everything it inputs, in the order of the pages and without comments."""
    text = without_comments(path.read_text(encoding="utf-8")) if path.exists() else ""
    return INPUT.sub(lambda m: in_place(input_file(folder, m.group(1)), folder), text)


def write_supplement(names: list[str], paper: Path) -> None:
    """List the tables that the text does not show itself, and give the numbers of the supplement to the references in the text."""
    head = "% Written by experiments/make_paper.py\n"
    for file in (SUPPLEMENT, NUMBERS):
        (paper / file).write_text(head, encoding="utf-8")
    shown = {n for text in sources(paper / "main.tex", paper).values() if text for n in re.findall(r"\\input\{tables/([^}]+)\}", text)}
    rest = [n for n in names if n not in shown]
    (paper / SUPPLEMENT).write_text(head + "".join(f"\\input{{tables/{n}}}\n" for n in rest), encoding="utf-8")
    count, lines = Counter(), []
    for kind, name in re.findall(r"\\label\{(tab|fig|note|alg):([^}]+)\}", in_place(paper / "supplement.tex", paper)):
        count[kind] += 1  # every kind has its own numbers: Table S1, Fig. S1, Section S1, Algorithm S1
        lines.append(f"\\newlabel{{{kind}:{name}}}{{{{S{count[kind]}}}{{1}}{{}}{{}}{{}}}}\n")
    (paper / NUMBERS).write_text(head + "".join(lines), encoding="utf-8")


def check_file(name: Path, text: str, paper: Path) -> list[str]:
    problems, plain = [], re.sub(r"\\[{}\\]", "", text)
    if plain.count("{") != plain.count("}"):
        problems.append(f"{name}: {plain.count('{')} opening and {plain.count('}')} closing braces")
    stack: list[str] = []
    for kind, environment in re.findall(r"\\(begin|end)\{([^}]+)\}", text):
        if kind == "begin":
            stack.append(environment)
        elif not stack or stack.pop() != environment:
            problems.append(f"{name}: \\end{{{environment}}} without its \\begin")
    problems += [f"{name}: \\begin{{{e}}} is never closed" for e in stack]
    if len(re.findall(r"(?<!\\)\$", text)) % 2:
        problems.append(f"{name}: odd number of dollar signs")
    problems += [f"{name}: character {c!r} may not print" for c in sorted(set(re.findall(r"[^\x00-\x7f]", text)))]
    figures = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text)
    return problems + [f"{name}: missing figure {f}" for f in figures if not (paper / f).exists()]


def check(paper: Path) -> list[str]:
    """Everything that would stop a build or print a question mark in the paper."""
    entries, problems = set(re.findall(r"^@\w+\{([^,\s]+)", (paper / "references.bib").read_text(encoding="utf-8"), flags=re.M)), []
    for document in DOCUMENTS:
        files = sources(paper / document, paper)
        problems += [f"missing file {p.relative_to(paper)}" for p, text in files.items() if text is None]
        texts = {p: t for p, t in files.items() if t is not None}
        problems += [p for path, text in texts.items() for p in check_file(path.relative_to(paper), text, paper)]
        whole = "\n".join(texts.values())
        labels = Counter(re.findall(r"\\(?:new)?label\{([^}]+)\}", whole))
        problems += [f"label {k} is defined {n} times" for k, n in labels.items() if n > 1]
        problems += [f"reference to unknown label {k}" for k in sorted(set(re.findall(r"\\(?:eq|page)?ref\{([^}]+)\}", whole)) - set(labels))]
        cited = {k.strip() for group in re.findall(r"\\cite\{([^}]+)\}", whole) for k in group.split(",")}
        problems += [f"citation of unknown entry {k}" for k in sorted(cited - entries)]
        print(f"{document}: {len(texts)} files, {len(labels)} labels, {len(cited)} of {len(entries)} references cited")
    return problems


# ---------------------------------------------------------------- flat folder and PDF files


def flat(path: Path, folder: Path) -> str:
    """The file with everything it inputs. Comment lines, among them the notes to the authors, are left out."""
    text = re.sub(r"^[ \t]*%.*\n", "", path.read_text(encoding="utf-8"), flags=re.M)
    text = INPUT.sub(lambda m: flat(input_file(folder, m.group(1)), folder).strip("\n"), text)
    return re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{[^}]*/([^}/]+)\}", r"\1{\2}", text)


def flatten(paper: Path, target: Path) -> None:
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir()
    for document in DOCUMENTS:
        text = flat(paper / document, paper)
        (target / document).write_text(text, encoding="utf-8", newline="\n")
        for name in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text):
            shutil.copy2(paper / "figures" / name, target / name)
    shutil.copy2(paper / "references.bib", target / "references.bib")


def log_problems(log: str) -> list[str]:
    """Errors, open references, and lines, pages or tables that are too large."""
    log = re.sub(r"(?<=.{79})\n", "", log)  # LaTeX breaks the lines of its log
    found = re.findall(r"^! .*|^.*Warning: (?:Reference|Citation) .*undefined.*|^.*multiply.defined.*", log, flags=re.M)
    outside = r"^(Overfull \\[hv]box \(([\d.]+)pt too (?:wide|high)\).*)", r"^(.*Warning: Float too large for page by ([\d.]+)pt.*)"
    return found + [line for pattern in outside for line, points in re.findall(pattern, log, flags=re.M) if float(points) > TOO_LARGE]


def build(folder: Path) -> list[str]:
    """Run LaTeX and BibTeX in the flat folder and keep the PDF files and main.bbl."""
    problems = []
    for name in (Path(d).stem for d in DOCUMENTS):
        latex = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"]
        bibtex = [["bibtex", name]] if "\\bibliography{" in (folder / f"{name}.tex").read_text(encoding="utf-8") else []
        for command in (latex, *bibtex, latex, latex, latex):
            done = subprocess.run(command, cwd=folder, capture_output=True, text=True, errors="replace")
            if done.returncode:
                break
        log = (folder / f"{name}.log").read_text(encoding="utf-8", errors="replace")
        here = log_problems(log) + ([f"{command[0]} failed: {done.stdout[-1500:]}"] if done.returncode else [])
        problems += [f"{name}: {p}" for p in here]
        pages = re.search(r"Output written on .*?\((\d+) pages?", re.sub(r"\n", "", log))
        print(f"{name}.pdf: {pages.group(1) if pages else 0} pages, {len(here)} problems")
        for end in ("aux", "log", "lot", "out", "blg", "spl") if not here else ():
            (folder / f"{name}.{end}").unlink(missing_ok=True)
    return problems


def main(cfg: dict, pdf: bool) -> None:
    if not (PAPER / "main.tex").exists():
        print("There is no paper/main.tex here. The tables and figures are in results/tables and results/figures.")
        return
    write_supplement(copy_results(resolve(cfg["paths"]["results"]).parent, PAPER), PAPER)
    problems = check(PAPER)
    if pdf and not problems:
        flatten(PAPER, PAPER / "submission")
        problems = build(PAPER / "submission")
    print("\n".join(problems) if problems else "no problem found")
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", action="store_true", help="build main.pdf and supplement.pdf in paper/submission")
    arguments, config = config_from_args(parser)
    main(config, arguments.pdf)
