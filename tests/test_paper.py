"""The LaTeX checker, the generated tables, the method figures, and the division of the grid among workers."""
import io
import re
import sys

import numpy as np
import pandas as pd
import pytest

from experiments import make_diagrams, make_paper, run_experiments
from experiments.make_tables import LONG_TEXT, latex
from losses.label_space import SPACES

MAIN = r"""\documentclass{elsarticle}
\input{sections/08_supplement_numbers}
\begin{document}
%% AUTHORS: a note that stays out of the submission
\input{sections/text}
\end{document}
"""
SUPPLEMENT = r"""\documentclass{elsarticle}
\begin{document}
\input{sections/07_supplement}
\end{document}
"""
TEXT = r"""As \cite{known} shows in \eqref{eq:one} and Tables~\ref{tab:a} and \ref{tab:b}, 5\% of $x$ is $y$. % a { comment with \ref{nothing}
\begin{equation} x = \{1\} \label{eq:one} \end{equation}
\input{tables/a}
\includegraphics[width=\linewidth]{figures/plot.pdf}
"""


@pytest.fixture()
def paper(tmp_path):
    for name in ("results/tables", "results/figures", "paper/sections"):
        (tmp_path / name).mkdir(parents=True)
    frame = pd.DataFrame({"Method_1": ["a & b", "c"], "p": ["<0.001", None], "Text": ["w" * 60, "short"]})
    for name in ("a", "b"):
        (tmp_path / "results/tables" / f"{name}.tex").write_text(latex(frame, f"Table 100% {name}", name), encoding="utf-8")
    (tmp_path / "results/figures/plot.pdf").write_bytes(b"%PDF")
    folder = tmp_path / "paper"
    (folder / "main.tex").write_text(MAIN, encoding="utf-8")
    (folder / "supplement.tex").write_text(SUPPLEMENT, encoding="utf-8")
    (folder / "sections/text.tex").write_text(TEXT, encoding="utf-8")
    (folder / "references.bib").write_text("@article{known,\n title={x}}\n@article{spare,\n title={y}}\n", encoding="utf-8")
    make_paper.write_supplement(make_paper.copy_results(tmp_path / "results", folder), folder)
    return folder


def test_supplement_holds_the_tables_that_the_text_does_not_show(paper):
    supplement, numbers = ((paper / name).read_text(encoding="utf-8") for name in (make_paper.SUPPLEMENT, make_paper.NUMBERS))
    assert re.findall(r"\\input\{([^}]+)\}", supplement) == ["tables/b"]
    assert re.findall(r"\\newlabel\{([^}]+)\}\{\{(\w+)\}", numbers) == [("tab:b", "S1")]  # the text refers to it as Table S1
    assert make_paper.check(paper) == []


def test_notes_figures_and_tables_of_the_supplement_get_their_numbers(paper):
    notes = r"""\section{Data} \label{note:data} % \label{note:old}
\begin{table} \caption{T} \label{tab:typed} \end{table}
\begin{figure} \caption{F} \label{fig:cases} \end{figure}
\section{Results} \label{note:results}
\begin{equation} y \label{eq:own} \end{equation}
"""
    (paper / "sections/notes.tex").write_text(notes, encoding="utf-8")
    (paper / "supplement.tex").write_text(SUPPLEMENT.replace(r"\input", "\\input{sections/notes}\n\\input", 1), encoding="utf-8")
    make_paper.write_supplement(["a", "b"], paper)
    numbers = re.findall(r"\\newlabel\{([^}]+)\}\{\{(\w+)\}", (paper / make_paper.NUMBERS).read_text(encoding="utf-8"))
    assert numbers == [("note:data", "S1"), ("tab:typed", "S1"), ("fig:cases", "S1"), ("note:results", "S2"), ("tab:b", "S2")]


def test_tables_of_an_earlier_run_leave_the_paper(paper):
    for name in ("99_earlier", "own"):
        (paper / "tables" / f"{name}.tex").touch()
    assert make_paper.copy_results(paper.parent / "results", paper) == ["a", "b"]
    assert sorted(p.stem for p in (paper / "tables").iterdir()) == ["a", "b", "own"]  # only numbered files are generated


def test_a_skipped_figure_leaves_the_paper(paper):
    for name in ("efficiency", "own"):
        (paper / "figures" / f"{name}.pdf").touch()
    make_paper.copy_results(paper.parent / "results", paper)
    assert sorted(p.stem for p in (paper / "figures").iterdir()) == ["own", "plot"]


def test_submission_folder_is_flat_and_free_of_notes(paper):
    make_paper.flatten(paper, paper / "submission")
    assert sorted(p.name for p in (paper / "submission").iterdir()) == ["main.tex", "plot.pdf", "references.bib", "supplement.tex"]
    text = (paper / "submission/main.tex").read_text(encoding="utf-8")
    assert "AUTHORS" not in text and "\\input" not in text and r"\includegraphics[width=\linewidth]{plot.pdf}" in text
    assert r"\label{tab:a}" in text and r"\newlabel{tab:b}" in text and r"\label{tab:b}" in (paper / "submission/supplement.tex").read_text(encoding="utf-8")


def test_nothing_happens_without_the_sources_of_the_paper(monkeypatch, tmp_path, capsys):
    """The public repository holds the code without the folder paper/."""
    monkeypatch.setattr(make_paper, "PAPER", tmp_path / "paper")
    make_paper.main({}, pdf=True)
    assert "no paper/main.tex" in capsys.readouterr().out and list(tmp_path.iterdir()) == []


def test_problems_in_the_log_are_found():
    long = "LaTeX Warning: Reference `tab:a_very_long_name_of_a_table_that_breaks_the_line' on page 1 undefined on input line 5."
    log = "\n".join([
        "Overfull \\hbox (3.0pt too wide) in paragraph at lines 1--2", "Overfull \\hbox (12.5pt too wide) in paragraph at lines 3--4",
        "Overfull \\vbox (8.14786pt too high) has occurred while \\output is active []", "Overfull \\vbox (0.6pt too high) has occurred while \\output is active []",
        long[:79], long[79:], "Package natbib Warning: Citation `x' on page 2 undefined on input line 9.", "! Undefined control sequence.", "All fine.",
        "LaTeX Warning: Float too large for page by 31.7pt on input line 60.", "LaTeX Warning: Float too large for page by 0.4pt on input line 90.",
    ])
    assert make_paper.log_problems(log) == [
        long, "Package natbib Warning: Citation `x' on page 2 undefined on input line 9.", "! Undefined control sequence.",
        "Overfull \\hbox (12.5pt too wide) in paragraph at lines 3--4", "Overfull \\vbox (8.14786pt too high) has occurred while \\output is active []",
        "LaTeX Warning: Float too large for page by 31.7pt on input line 60.",
    ]


@pytest.mark.parametrize("old, new, message", [
    (r"\cite{known}", r"\cite{known,other}", "unknown entry other"),
    (r"\ref{tab:a}", r"\ref{tab:c}", "unknown label tab:c"),
    (r"\end{equation}", "", "never closed"),
    (r"$y$", r"$y", "dollar"),
    (r"\{1\}", "{1", "braces"),
    (r"\input{tables/a}", r"\input{tables/a}\input{tables/z}", "missing file"),
    ("shows", "shows \u2013", "may not print"),
])
def test_checker_finds_each_kind_of_mistake(paper, old, new, message):
    file = paper / "sections/text.tex"
    text = file.read_text(encoding="utf-8")
    assert old in text
    file.write_text(text.replace(old, new), encoding="utf-8")
    assert any(message in p for p in make_paper.check(paper)), make_paper.check(paper)


def test_long_columns_wrap_and_special_characters_are_escaped():
    text = latex(pd.DataFrame({"a_b": ["x < 1 & 5%"], "long": ["w" * (LONG_TEXT + 1)]}), "C", "l")
    assert r"\begin{tabular}{lL{0.60\textwidth}}" in text and r"a\_b" in text and r"x $<$ 1 \& 5\%" in text


def test_intervals_move_below_their_values_in_wide_tables():
    value, cells = "+0.012 [-0.034, 0.058]", r"\stacked{+0.012}{[$-$0.034, 0.058]}"
    assert latex(pd.DataFrame({c: [value] for c in "abc"}), "C", "l").count(cells) == 3
    assert r"+0.012 [$-$0.034, 0.058] & 1 \\" in latex(pd.DataFrame({"a": [value], "b": [1]}), "C", "l")
    names = latex(pd.DataFrame({"a": ["grades 1-3, power of -0.5, Swin-Tiny, OCT-2, 1e-05"]}), "C", "l")
    assert "grades 1--3, power of $-$0.5, Swin-Tiny, OCT-2, 1e-05" in names


def test_long_names_use_both_lines_of_a_row_with_intervals():
    value = "+0.012 [-0.034, 0.058]"
    frame = pd.DataFrame({"Method": ["RetinaHMF-Net, no paired eyes", "Reliability learned with the evidence", "Sum"]} | {c: [value] * 3 for c in "abc"})
    text = latex(frame, "C", "l")
    assert r"{@{}l@{}}RetinaHMF-Net,\\no paired eyes\end{tabular}" in text and r"Reliability learned\\with the evidence" in text and r"Sum & \stacked" in text
    assert "RetinaHMF-Net, no paired eyes &" in latex(frame[["Method", "a"]], "C", "l")  # rows of one line stay as they are


def test_names_of_columns_wrap_if_they_make_a_wide_table_wider():
    names = [f"Difference between both methods {i}" for i in range(4)]
    text = latex(pd.DataFrame({n: ["1"] for n in names}), "C", "l")
    assert text.count(r"\begin{tabular}[b]{@{}l@{}}Difference between\\both methods") == 4
    assert r"[b]" not in latex(pd.DataFrame({n: ["1"] for n in names[:2]}), "C", "l")  # not wide
    assert r"[b]" not in latex(pd.DataFrame({n: ["x" * 40] for n in names}), "C", "l")  # the cells are wider


def test_list_of_tables_gets_the_first_sentence():
    text = latex(pd.DataFrame({"a": [1]}), "Tests (QWK) of 5% of the eyes; more is better. Second sentence", "l")
    assert r"\caption[{Tests of 5\% of the eyes}]{Tests (QWK) of 5\% of the eyes; more is better. Second sentence.}" in text


def test_long_tables_run_over_several_pages():
    text = latex(pd.DataFrame({"a": range(60)}), "C", "l")
    assert text.startswith(r"\clearpage") and r"\begin{longtable}{l}" in text and "adjustbox" not in text and text.count(r"\label{tab:l}") == 1
    tall = pd.DataFrame({c: ["+0.012 [-0.034, 0.058]"] * 16 for c in "abc"})  # every row takes two lines
    assert "longtable" in latex(tall, "C", "l") and "longtable" not in latex(tall[:15], "C", "l") + latex(tall, "C", "02_datasets")


def test_label_figure_uses_the_partitions_of_the_code():
    """The names in the figure follow the order of the partitions in losses/label_space.py."""
    for task, names in make_diagrams.PARTITIONS.items():
        space = SPACES[task]
        assert len(names) == len(space.partitions) and len(make_diagrams.SHORT[task]) == space.num_classes
    five, three, none = ([make_diagrams.SPACES["dr"].encode(x) for x in labels] for _, labels in make_diagrams.SCHEMES["dr"])
    assert SPACES["dr"].scheme(np.array(five)).tolist() == [True] * 6
    assert SPACES["dr"].scheme(np.array(three)).tolist() == [False, True, False, False, True, True]
    assert none == []


def test_fusion_figure_shows_what_its_caption_says():
    none, strong, healthy = [0.0] * 5, [0.0, 2.0, 16.0, 0.0, 0.0], [30.0, 0.0, 0.0, 1.0, 1.0]
    twice, _ = make_diagrams.opinions(none, none, strong, strong, [0.95, 0.95], [1.0, 1.0])
    assert np.allclose(twice[0], twice[2], atol=1e-5)  # one finding on both images is counted once
    missing, _ = make_diagrams.opinions(none, strong, strong, strong, [0.9, 0.95], [1.0, 0.0])
    assert np.allclose(missing[0], missing[2], atol=1e-5) and missing[1, 2] == 1
    against, conflict = make_diagrams.opinions(healthy, [2 * v for v in strong], none, none, [0.98, 0.98], [1.0, 1.0])
    assert against[2, 2] > against[:2, 2].max() and conflict > 0.4


def test_workers_share_the_grid_without_overlap(monkeypatch, tmp_path):
    """Every run belongs to exactly one worker, and the parent passes its own arguments on."""
    done, started, parts = [], [], []
    monkeypatch.setattr(run_experiments, "RetinaStore", lambda cfg: None)
    monkeypatch.setattr(run_experiments, "TokenSource", lambda cfg, device: None)
    monkeypatch.setattr(run_experiments, "run", lambda cfg, name, *_, **__: done.append((name, cfg["seed"], cfg["data"]["fold"])))
    base = ["run_experiments", "--groups", "unimodal", "main", "--seeds", "0", "1", "--set", f"paths.results={tmp_path.as_posix()}/runs"]

    class Process:
        def __init__(self, command, stdin):
            started.append(command)
            parts.append(stdin.read())

        def wait(self):
            return 0

    monkeypatch.setattr(run_experiments.subprocess, "Popen", Process)
    monkeypatch.setattr("sys.argv", [*base, "--workers", "3"])
    with pytest.raises(SystemExit, match="30 runs are missing"):  # these processes do nothing, so there is no second round
        run_experiments.main()
    assert len(started) == 3
    for command, part in zip(started, parts):
        monkeypatch.setattr("sys.argv", command[3:])
        monkeypatch.setattr("sys.stdin", io.StringIO(part))
        run_experiments.main()
    assert len(done) == len(set(done)) == 3 * 2 * 5


def test_new_workers_take_over_what_a_stopped_one_has_left(tmp_path):
    """Here every process dies after its first run, and one run always fails."""
    script = (
        "import json, pathlib, sys\n"
        "for name, seed, fold in json.load(sys.stdin)['jobs']:\n"
        "    if name != 'broken':\n"
        "        pathlib.Path(sys.argv[1], f'{name}{seed}{fold}').touch()\n"
        "        sys.exit(3)\n"
    )
    jobs = [("broken", 0, 0), *(("good", 0, fold) for fold in range(5))]
    missing = lambda: [job for job in jobs if not (tmp_path / "{}{}{}".format(*job)).exists()]
    command = [sys.executable, "-I", "-c", script, str(tmp_path)]
    assert run_experiments.share(command, missing, 2, float("inf"), pause=0.0) == [("broken", 0, 0)]
