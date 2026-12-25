"""Result figures as PDF (paper) and PNG (preview) in results/figures.

    python -I run.py experiments.make_figures

Reads the files of experiments.analyse and the stored predictions. A figure whose runs are
not finished yet is skipped. Every method keeps one colour in all figures.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from evaluation.metrics import risk_coverage
from evaluation.results import Predictions, load
from experiments.analyse import CONVENTIONAL, FULL, LEVEL_CUTS, PRIMARY, PUBLISHED, UNPAIRED_ONLY
from experiments.late_fusion import SOURCES, WEIGHTS
from experiments.make_tables import CONDITION_NAMES, CURVE_NAMES, METRIC_NAMES, NAMES, SET_NAMES, TASKS, Results
from experiments.run_experiments import CURVES, FRACTIONS, GROUPS, START_FRACTIONS
from utils.config import config_from_args, resolve

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, RED, PLUM = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#ec4647", "#8a2f7c"
CONTRAST = "#404040"  # a conventional network, which shares neither the encoders nor the unpaired images with the others
COLOUR = {
    FULL: BLUE, "unimodal_fundus": ORANGE, "unimodal_oct": AQUA, "fusion_product": YELLOW, "fusion_concat": RED,
}
FIXED_RULES = ("fusion_average", "fusion_product", "fusion_dempster")  # branches trained together, combined by a rule without weights
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#257de0", "#0e3d7e"])
TWO = 6.47  # inches: the text width of the paper, so that every font keeps its size in print
DR_CLASSES = ("No DR", "NPDR", "PDR")

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "legend.frameon": False, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.major.size": 0, "ytick.major.size": 0, "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "pdf.fonttype": 42,
    "savefig.dpi": 300, "figure.constrained_layout.use": True,
})
DOT = {"marker": "o", "markersize": 6, "markeredgecolor": "white", "markeredgewidth": 1.0}
HOLLOW = {"markerfacecolor": "white", "markeredgewidth": 1.2, "markersize": 5}
DOTTED = (0, (1, 1.1))  # RetinaHMF-Net without paired training eyes, or with other cuts between the DR levels
CLEAR = {"frameon": True, "framealpha": 1, "edgecolor": "none"}  # a legend on white, so that no line crosses its text
DASHED = {"color": MUTED, "linewidth": 0.8, "linestyle": (0, (4, 3)), "zorder": 1}  # reference lines only


# ---------------------------------------------------------------- diagnosis


def mean_roc(pred: Predictions, grid: np.ndarray) -> np.ndarray:
    """Sensitivity at fixed false-positive rates, averaged over the seeds like every reported AUROC."""
    curves = []
    for m in range(pred.raw.shape[1]):
        order = np.argsort(-pred.raw[:, m, 1], kind="stable")
        hit = pred.y[order] == 1
        curves.append(np.interp(grid, np.r_[0, np.cumsum(~hit) / (~hit).sum()], np.r_[0, np.cumsum(hit) / hit.sum()]))
    return np.mean(curves, 0)


def confusion(ax, pred: Predictions, names: tuple[str, ...]) -> None:
    k, models = len(names), pred.decision.shape[1]
    table = sum(np.bincount(pred.y * k + pred.decision[:, m], minlength=k * k).reshape(k, k) for m in range(models)) / models
    share = table / table.sum(1, keepdims=True)
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{100 * share[i, j]:.0f}%", ha="center", va="center", color="white" if share[i, j] > 0.66 else INK, fontsize=8)
    ax.set_xticks(range(k), names)
    ax.set_yticks(range(k), [f"{n}\n(n={int((pred.y == i).sum())})" for i, n in enumerate(names)])
    ax.set_xticks(np.arange(k - 1) + 0.5, minor=True)
    ax.set_yticks(np.arange(k - 1) + 0.5, minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Prediction")


def diagnosis(cfg: dict, r: Results) -> plt.Figure | None:
    runs = {FULL: NAMES[FULL], UNPAIRED_ONLY: "No training pairs"} | {n: NAMES[n] for n in SOURCES}
    dme, dr = {n: load(cfg, n, "dme") for n in runs}, {n: load(cfg, n, "dr") for n in (FULL, UNPAIRED_ONLY, "unimodal_fundus")}
    if any(p is None for p in (*dme.values(), *dr.values())):
        return None
    fig, axes = plt.subplots(1, 4, figsize=(TWO, 2.3), width_ratios=[1.5, 1, 1, 1])
    grid = np.linspace(0, 1, 201)
    for n, name in runs.items():
        style = {"color": COLOUR[FULL], "linestyle": DOTTED, "zorder": 4} if n == UNPAIRED_ONLY else {"color": COLOUR[n]}  # the same model, other training data
        axes[0].plot(grid, mean_roc(dme[n].labelled(), grid), label=f"{name} ({r.row(n, 'dme', 'auroc')['estimate']:.3f})", **style)
    axes[0].plot([0, 1], [0, 1], **DASHED)
    axes[0].set(xlabel="1 \u2212 specificity", ylabel="Sensitivity", title="(a) DME, ROC curve", xlim=(-0.01, 1), ylim=(0, 1.02))
    axes[0].legend(loc="lower right", title="AUROC", title_fontsize=7.5, handlelength=1.4, **CLEAR)
    for ax, (n, pred), letter in zip(axes[1:], dr.items(), "bcd"):
        confusion(ax, pred.labelled(), DR_CLASSES)
        ax.set_title(f"({letter}) {runs[n]}")
    axes[1].set_ylabel("DR, reference")
    for ax in axes[2:]:
        ax.set_yticklabels([])  # the same eyes
    return fig


# ---------------------------------------------------------------- data efficiency


TRAINING = {  # RetinaHMF-Net with other training data, and a conventional network
    "retinahmf": {"color": BLUE, "zorder": 4}, "no_pairing": {"color": MAGENTA, "marker": "s"}, "pairs_only": {"color": GREEN, "marker": "^"},
    "pairs_no_reliability": {"color": GREEN, "marker": "^", "linestyle": (0, (4, 2)), "markeredgecolor": GREEN} | HOLLOW,
    "endtoend": {"color": CONTRAST, "marker": "D", "markersize": 5},
}
METHODS = {
    "retinahmf": {"color": BLUE, "zorder": 4}, "product": {"color": YELLOW, "marker": "s"}, "concat": {"color": RED, "marker": "^"},
    "transformer": {"color": PLUM, "marker": "D", "markersize": 5},
}


def draw_efficiency(r: Results, curves: dict[str, dict], extra: Callable | None = None) -> plt.Figure | None:
    """Performance against the share of the paired training patients. A point is drawn when all of its seeds are finished."""
    if not r.has(FULL) or not any(r.has(f"efficiency_retinahmf_{round(100 * f)}") for f in FRACTIONS):
        return None
    seeds = max(r.seeds.values(), default=0)

    def line(ax, runs: list[tuple[float, str]], task: str, condition: str = "complete", band: bool = False, **style) -> None:
        found = [(100 * f, r.row(n, task, PRIMARY[task], condition=condition)) for f, n in runs if r.seeds.get(n, 0) == seeds]
        x, rows = [p for p, v in found if v is not None], [v for _, v in found if v is not None]
        if len(x) < 2:
            return
        if band:
            ax.fill_between(x, [v["low"] for v in rows], [v["high"] for v in rows], color=style["color"], alpha=0.12, linewidth=0)
        ax.plot(x, [v["estimate"] for v in rows], **(DOT | {"zorder": 3} | style))

    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.75))
    for ax, (task, label), best, letter in zip(axes, TASKS.items(), SOURCES, "ab"):
        for curve, style in curves.items():
            line(ax, [*((f, f"efficiency_{curve}_{round(100 * f)}") for f in FRACTIONS), (1, CURVES[curve][1])], task, band=curve == "retinahmf", label=CURVE_NAMES[curve], **style)
        if extra is not None:
            extra(line, ax, task)
        single = r.row(best, task, PRIMARY[task])
        if single is not None:
            ax.plot([0, 100], [single["estimate"]] * 2, label="Better single modality, all pairs", **DASHED)
        ax.set(xlabel="Paired training patients (%)", ylabel=METRIC_NAMES[PRIMARY[task]], xticks=[0, 10, 25, 50, 100], title=f"({letter}) {label}")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper left", ncols=2, handlelength=2.4)
    return fig


def efficiency(cfg: dict, r: Results) -> plt.Figure | None:
    """RetinaHMF-Net with other training data, and the conventional networks from ImageNet weights and from our encoders."""
    def extra(line, ax, task: str) -> None:
        line(ax, [(f, f"start_retinal_{round(100 * f)}") for f in START_FRACTIONS], task, label="Concatenation, end to end from our encoders",
             color=CONTRAST, linestyle=DOTTED, marker="D", markeredgecolor=CONTRAST, **(HOLLOW | {"markersize": 4.5}))
        line(ax, [*((f, f"efficiency_retinahmf_{round(100 * f)}") for f in FRACTIONS), (1, FULL)], task, LEVEL_CUTS,
             label="RetinaHMF-Net, fitted DR cuts", color=BLUE, linestyle=DOTTED, markeredgecolor=BLUE, **HOLLOW)

    return draw_efficiency(r, TRAINING, extra)


def fusion_efficiency(cfg: dict, r: Results) -> plt.Figure | None:
    """RetinaHMF-Net and other fusion methods that learn from the same images."""
    return draw_efficiency(r, METHODS)


# ---------------------------------------------------------------- robustness


def robustness(cfg: dict, r: Results) -> plt.Figure | None:
    runs = [n for n in (FULL, "fusion_product", "fusion_concat") if r.has(n)]
    if FULL not in runs:
        return None
    names = list(CONDITION_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.75), sharey=True)
    for ax, (task, label) in zip(axes, TASKS.items()):
        for i, n in enumerate(runs):
            rows = [r.row(n, task, PRIMARY[task], condition=c) for c in names]
            y = np.arange(len(names)) + (i - (len(runs) - 1) / 2) * 0.24
            for place, v in zip(y, rows):
                if v is not None:
                    ax.plot([v["low"], v["high"]], [place, place], color=COLOUR[n], linewidth=1.2, alpha=0.55)
            ax.plot([np.nan if v is None else v["estimate"] for v in rows], y, linestyle="none", color=COLOUR[n], label=NAMES[n], **DOT)
        ax.set(xlabel=METRIC_NAMES[PRIMARY[task]], title=f"({'ab'[task == 'dme']}) {label}")
        ax.grid(axis="y", visible=False)
        for edge in (0.5, 2.5, 5.5):  # complete | missing | degraded as in training | new degradations
            ax.axhline(edge, color=GRID, linewidth=0.8)
    axes[0].set_yticks(range(len(names)), [CONDITION_NAMES[c] for c in names])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=3)
    return fig


# ---------------------------------------------------------------- calibration and selective prediction


def reliability_curve(pred: Predictions, bins: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Mean calibrated confidence and accuracy in bins with the same number of cases, all seeds together."""
    confidence = pred.prob.max(2).ravel()
    correct = (pred.prob.argmax(2) == pred.y[:, None]).ravel()
    parts = np.array_split(np.argsort(confidence, kind="stable"), bins)
    return np.array([confidence[i].mean() for i in parts]), np.array([correct[i].mean() for i in parts])


def calibration(cfg: dict, r: Results) -> plt.Figure | None:
    runs = [FULL, "fusion_product", "fusion_concat"]
    fig, axes = plt.subplots(2, 2, figsize=(TWO, 4.6))
    for column, (task, label) in enumerate(TASKS.items()):
        top, bottom = axes[:, column]
        for n in runs:
            pred = load(cfg, n, task)
            if pred is None:
                plt.close(fig)
                return None
            pred = pred.labelled()
            top.plot(*reliability_curve(pred), color=COLOUR[n], label=f"{NAMES[n]} (ECE {r.row(n, task, 'ece')['estimate']:.3f})", **DOT)
            curves = [risk_coverage(1 - p.max(1), (p.argmax(1) != pred.y).astype(float)) for p in pred.raw.transpose(1, 0, 2)]
            coverage, risk = curves[0][0], np.mean([c[1] for c in curves], 0)
            keep = coverage >= 0.1  # the first few cases make the risk jump between 0 and 1
            bottom.plot(100 * coverage[keep], 100 * risk[keep], color=COLOUR[n], label=f"{NAMES[n]} (AURC {r.row(n, task, 'aurc')['estimate']:.3f})")
        low = 1 / pred.prob.shape[2]
        top.plot([low, 1], [low, 1], **DASHED)
        top.set(xlabel="Confidence", ylabel="Accuracy", title=f"({'ab'[column]}) {label}, calibration", ylim=(None, 1.02))
        top.legend(loc="best", handlelength=1.4, **CLEAR)
        bottom.set(xlabel="Eyes kept, most certain first (%)", ylabel="Errors among them (%)", title=f"({'cd'[column]}) {label}, risk and coverage")
        height = bottom.get_ylim()[1] * 1.35
        bottom.set_ylim(-0.02 * height, height)  # a curve at zero stays visible
        bottom.legend(loc="upper left", handlelength=1.4, **CLEAR)
    return fig


# ---------------------------------------------------------------- differences with intervals


def forest(r: Results, groups: list[tuple[str, str, list[str]]]) -> plt.Figure | None:
    """Full model minus every alternative, with the bootstrap interval; right of zero the full model is better."""
    d = r.differences
    rows = [(title, family, n) for title, family, names in groups for n in names if ((d["family"] == family) & (d["b"] == n)).any()]
    if not rows:
        return None
    place, places, heads, last = 0.0, [], [], None
    for title, _, _ in rows:
        if title != last:
            place += 0.9 if last is not None else 0.0
            heads.append((place, title))
            place, last = place + 1.0, title
        places.append(place)
        place += 1.0
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 0.55 + 0.19 * place), sharey=True)
    for ax, (task, label) in zip(axes, TASKS.items()):
        for y, (_, family, n) in zip(places, rows):
            hit = d[(d["family"] == family) & (d["b"] == n) & (d["task"] == task) & (d["metric"] == PRIMARY[task]) & (d["condition_b"] == "complete")]
            if hit.empty:
                continue
            v = hit.iloc[0]
            clear = v["p_holm"] < 0.05
            ax.plot([v["low"], v["high"]], [y, y], color=BLUE, linewidth=1.4)
            ax.plot(v["difference"], y, marker="o", markersize=6, color=BLUE if clear else "white", markeredgecolor=BLUE, markeredgewidth=1.3)
        ax.axvline(0.0, **DASHED)
        ax.margins(x=0.08)  # keeps the outer tick labels of the two panels apart
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set(title=f"({'ab'[task == 'dme']}) {label}", xlabel=f"Difference in {METRIC_NAMES[PRIMARY[task]]}")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([y for y, _ in heads] + places, [t for _, t in heads] + [NAMES[n] for _, _, n in rows])
    for text in axes[0].get_yticklabels()[: len(heads)]:
        text.set(fontweight="bold", color=INK)
    axes[0].set_ylim(place - 0.4, -0.6)
    return fig


def fusion_differences(cfg: dict, r: Results) -> plt.Figure | None:
    networks = [n for n in GROUPS["fusion"] if n not in FIXED_RULES]
    return forest(r, [
        ("One modality", "modality", list(SOURCES)), ("Late fusion of these two", "fusion", list(WEIGHTS)),
        ("Fusion network", "fusion", networks), ("Fixed rule", "fusion", list(FIXED_RULES)), ("Published model, reimplemented", "published models", list(PUBLISHED)),
        ("Trained end to end on the pairs", "fusion", list(CONVENTIONAL)),
    ])


def ablation_differences(cfg: dict, r: Results) -> plt.Figure | None:
    return forest(r, [
        ("Components", "ablation", list(GROUPS["ablation"])), ("Single decisions", "mechanism", list(GROUPS["mechanism"])),
        ("Task balancing", "balancing", list(GROUPS["balancing"])),
    ])


# ---------------------------------------------------------------- acquisition shortcuts


def shortcuts(cfg: dict, r: Results) -> plt.Figure | None:
    path = resolve(cfg["paths"]["results"]).parent / "audit" / "shortcuts.csv"
    if not path.exists():
        return None
    t = pd.read_csv(path)
    t = t[t["cue"].str.contains("background") & t["label"].isin(("any DR", "DME"))]
    t["kind"] = t["cue"].str.split().str[0]
    t["state"] = np.where(t["cue"].str.contains("harmonised"), "after", "before")
    wide = t.pivot_table(index=["label", "dataset", "population", "kind"], columns="state", values="estimate").reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.45))
    for ax, label in zip(axes, ("any DR", "DME")):
        part = wide[wide["label"] == label].sort_values("before").reset_index(drop=True)
        paired = {"all": "Paired set, all eyes", "mixed block": "Paired set, primary eyes", "wide-field eyes": "Paired set, wide-field eyes"}
        names = [
            f"{paired[v.population]}: {v.kind.replace('oct', 'OCT')}" if v.dataset == "paired" else SET_NAMES.get(v.dataset, v.dataset)
            for v in part.itertuples()
        ]
        y = np.arange(len(part))
        ax.hlines(y, part["after"], part["before"], color=AXIS, linewidth=1.2)
        ax.plot(part["before"], y, linestyle="none", color=ORANGE, label="As published", **DOT)
        ax.plot(part["after"], y, linestyle="none", color=BLUE, label="Harmonized", **DOT)
        ax.axvline(0.5, **DASHED)
        ax.set(xlabel="AUROC", title=f"({'ab'[label == 'DME']}) {label[0].upper()}{label[1:]}", xlim=(0.36, 1.0))
        ax.set_yticks(y, names)
        ax.set_ylim(-0.6, len(part) - 0.4)
        ax.grid(axis="y", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=2)
    return fig


FIGURES: dict[str, Callable[[dict, Results], plt.Figure | None]] = {
    "diagnosis": diagnosis, "efficiency": efficiency, "fusion_efficiency": fusion_efficiency, "robustness": robustness, "calibration": calibration,
    "fusion_differences": fusion_differences, "ablation_differences": ablation_differences, "shortcuts": shortcuts,
}


def save(fig: plt.Figure, folder: Path, name: str) -> None:
    for suffix in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{suffix}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main(cfg: dict) -> list[str]:
    root = resolve(cfg["paths"]["results"]).parent
    folder = root / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    r, done = Results(root / "analysis"), []
    for name, draw in FIGURES.items():
        for suffix in ("pdf", "png"):
            (folder / f"{name}.{suffix}").unlink(missing_ok=True)  # a skipped figure must not stay from an earlier run
        fig = draw(cfg, r)
        if fig is not None:
            save(fig, folder, name)
            done.append(name)
    print(f"figures in {folder}: {', '.join(done)}; waiting for runs: {', '.join(set(FIGURES) - set(done)) or 'none'}")
    return done


if __name__ == "__main__":
    main(config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))[1])
