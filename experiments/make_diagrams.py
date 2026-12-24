"""Method figures of the paper: label sets, architecture, and the behaviour of the fusion rule.

    python -I run.py experiments.make_diagrams

The label figure reads the partitions from losses/label_space.py and the fusion figure calls
models/uncertainty_fusion.py, so both show what the code does. The two example images of the
architecture come from IDRiD and OCTDL (both CC BY 4.0); name the sources in the caption.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from experiments.make_figures import AQUA, AXIS, BLUE, INK, MUTED, ORANGE, TWO, plt, save
from losses.label_space import SPACES, aggregate
from models.uncertainty_fusion import combine_evidence
from preprocessing.images import prepare_fundus, prepare_oct, read_image
from utils.config import config_from_args, resolve

SHORT = {"dr": ("No DR", "Mild", "Moderate", "Severe", "PDR"), "dme": ("Normal", "DME,\ncenter\nspared", "DME,\ncenter\ninvolved", "CNV", "Drusen")}
SCHEMES = {  # annotation schemes of the datasets as label sets over the fine classes
    "dr": (
        ("Five grades: DDR, IDRiD, DeepDRiD", ("0", "1", "2", "3", "4")),
        ("Three levels: paired set", ("0", "1|2|3", "4")),
        ("DR not labeled: all OCT sets", ()),
    ),
    "dme": (
        ("Four classes: OCT2017", ("0", "1|2", "3", "4")),
        ("Center involvement: MMRDR", ("0|3|4", "1", "2")),
        ("DME or not: paired set, IDRiD", ("0|3|4", "1|2")),
        ("Macula not labeled: DDR, DeepDRiD", ()),
    ),
}
PARTITIONS = {"dr": ("fine", "≤0", "≤1", "≤2", "≤3", "three"), "dme": ("fine", "DME", "center", "four")}


# ---------------------------------------------------------------- label sets and partitions


def label_sets() -> plt.Figure:
    """Each annotation as a bar over the classes that it allows, and the partitions its dataset is scored on."""
    fig, axes = plt.subplots(1, 2, figsize=(TWO, 2.05), width_ratios=[1, 1])
    for ax, task, title in zip(axes, ("dr", "dme"), ("(a) Diabetic retinopathy", "(b) Macula")):
        space, schemes, names = SPACES[task], SCHEMES[task], PARTITIONS[task]
        right = 5.35
        for c, name in enumerate(SHORT[task]):
            ax.text(c + 0.5, -0.12, name, ha="center", va="bottom", fontsize=7, color=INK, linespacing=0.95)
        for p, name in enumerate(names):
            ax.text(right + 0.42 * p, -0.12, name, ha="center", va="bottom", fontsize=7, color=INK, rotation=90)
        for r, (name, labels) in enumerate(schemes):
            y = r + 0.55
            ax.text(0.04, y - 0.33, name, fontsize=7, color=MUTED, va="center")
            sets = np.array([space.encode(label) for label in labels]) if labels else np.ones((1, space.num_classes))
            for label, row in zip(labels, sets):
                inside = np.flatnonzero(row)
                for run in np.split(inside, np.flatnonzero(np.diff(inside) > 1) + 1):
                    ax.add_patch(FancyBboxPatch((run[0] + 0.1, y - 0.12), len(run) - 0.2, 0.24, boxstyle="round,pad=0,rounding_size=0.1", facecolor=BLUE if len(inside) == 1 else ORANGE, linewidth=0))
                for g in np.flatnonzero(np.diff(inside) > 1):  # one label whose classes are not neighbours
                    left, end = inside[g] + 0.5, inside[g + 1] + 0.5
                    ax.plot([left, left, end, end], [y + 0.1, y + 0.21, y + 0.21, y + 0.1], color=ORANGE, linewidth=1.0, solid_joinstyle="round")
            if not labels:
                ax.plot([0.1, space.num_classes - 0.1], [y, y], color=AXIS, linewidth=1.0, linestyle=(0, (3, 2)))
            for p, on in enumerate(space.scheme(sets)):
                ax.plot(right + 0.42 * p, y, marker="o", markersize=4.6, color=INK if on else "white", markeredgecolor=INK if on else AXIS, markeredgewidth=0.8)
        ax.set(xlim=(0, right + 0.42 * len(names) - 0.1), ylim=(len(schemes) + 0.05, -0.95))
        ax.set_title(title)
        ax.axis("off")
    handles = [plt.Line2D([], [], color=BLUE, linewidth=5, label="label with one class"), plt.Line2D([], [], color=ORANGE, linewidth=5, label="label with several classes"),
               plt.Line2D([], [], color=INK, marker="o", linestyle="none", markersize=4.6, label="partition is scored"),
               plt.Line2D([], [], color="white", marker="o", linestyle="none", markersize=4.6, markeredgecolor=AXIS, label="not resolved by every label")]
    fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=7, handlelength=1.4)
    return fig


# ---------------------------------------------------------------- architecture


class Canvas:
    """Boxes and arrows in a coordinate system of 100 x height units."""

    def __init__(self, height: float) -> None:
        self.fig, self.ax = plt.subplots(figsize=(TWO, TWO * height / 100))
        self.ax.set(xlim=(0, 100), ylim=(height, 0))
        self.ax.axis("off")

    def box(self, x: float, y: float, w: float, h: float, text: str, face: str = "white", edge: str = AXIS) -> None:
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", facecolor=face, edgecolor=edge, linewidth=0.8, zorder=3))
        self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=INK, zorder=4, linespacing=1.12)

    def group(self, x: float, y: float, w: float, h: float, title: str) -> None:
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", facecolor="#f6f6f6", edgecolor="none", zorder=0))
        self.ax.text(x + w / 2, y + 0.9, title, ha="center", va="top", fontsize=7.4, fontweight="bold", color=INK, zorder=4)

    def arrow(self, start: tuple[float, float], end: tuple[float, float], colour: str = MUTED, dashed: bool = False, both: bool = False, bend: float = 0.0) -> None:
        self.ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle="<|-|>" if both else "-|>", mutation_scale=6, color=colour, linewidth=0.9, shrinkA=0, shrinkB=0,
            linestyle=(0, (3, 2)) if dashed else "-", connectionstyle=f"arc3,rad={bend}", zorder=2,
        ))

    def note(self, x: float, y: float, text: str, colour: str = MUTED, align: str = "center") -> None:
        self.ax.text(x, y, text, ha=align, va="center", fontsize=7, color=colour, zorder=5, linespacing=1.1)


def example_images(cfg: dict) -> tuple[np.ndarray, np.ndarray] | None:
    raw = resolve(cfg["paths"]["raw"])
    fundus = raw / "idrid" / "B. Disease Grading" / "1. Original Images" / "a. Training Set" / "IDRiD_005.jpg"
    scans = sorted((raw / "octdl" / "OCTDL" / "DME").glob("*.jpg"))
    if not fundus.exists() or not scans:
        return None
    return prepare_fundus(read_image(fundus)), prepare_oct(read_image(scans[0], gray=True))


def architecture(cfg: dict) -> plt.Figure:
    c = Canvas(54)
    light = {"fundus": "#fde3d6", "oct": "#d3f4ec", "shared": "#dbe9fb", "neutral": "white"}
    c.group(11.2, 0, 13.8, 54, "Stages 1 and 2:\nencoders")
    c.group(25.8, 0, 26.8, 54, "Stage 3: PSPL")
    c.group(53.4, 0, 32.6, 54, "Stage 3: TCUF, once per task")
    c.group(86.8, 0, 13.2, 54, "Answers")

    images = example_images(cfg)
    rows = {"fundus": 14.0, "oct": 41.0}
    for i, (kind, y) in enumerate(rows.items()):
        if images is not None:
            c.ax.imshow(images[i], extent=(0.4, 9.8, y + 4.7, y - 4.7), cmap="gray" if kind == "oct" else None, aspect="auto", zorder=3)
        c.note(5.1, y - 7.3 if kind == "fundus" else y - 6.3, "Fundus\nphotograph" if kind == "fundus" else "OCT B-scans", INK)
        c.arrow((10.1, y), (12.1, y))
        c.box(12.1, y - 4.4, 12, 8.8, "ConvNeXt-Tiny\n320 px" if kind == "fundus" else "Swin-Tiny\n224 px", light[kind])
        c.arrow((24.1, y), (26.6, y))
        c.box(26.6, y - 4.4, 11.6, 8.8, "Projection,\nposition" if kind == "fundus" else "Projection,\nposition,\nslice attention", light[kind])
    c.note(18.1, 27.5, "trained on\nunpaired public\ndata, then frozen;\ntokens are stored")
    c.note(5.1, 26.8, "one image\nmay be missing")

    # shared and private streams
    ys = {"private_f": 10.0, "shared_f": 21.0, "shared_o": 34.0, "private_o": 45.0}
    for name, y in ys.items():
        kind = "shared" if name.startswith("shared") else ("fundus" if name.endswith("f") else "oct")
        c.box(42.3, y - 2.8, 9.2, 5.6, name.split("_")[0].capitalize(), light[kind])
        c.arrow((38.2, rows["fundus" if name.endswith("f") else "oct"]), (42.3, y))
    c.arrow((46.0, 23.8), (46.0, 31.2), BLUE, dashed=True, both=True)
    c.note(46.9, 27.5, "align\n(pairs)", BLUE, "left")

    # evidence
    heads = {"private_f": ("Private\nevidence", 10.0, "fundus"), "shared": ("Shared\nevidence,\none per image", 23.0, "shared"),
             "synergy": ("Synergistic\nevidence", 34.0, "neutral"), "private_o": ("Private\nevidence", 45.0, "oct")}
    c.box(54.3, 7.2, 6.8, 40.6, "Task\nqueries")
    for name, y in ys.items():
        c.arrow((51.5, y), (54.3, y))
    for name, (text, y, kind) in heads.items():
        height = 8.6 if text.count("\n") == 2 else 6.2
        c.box(62.8, y - height / 2, 10.6, height, text, light[kind])
        c.arrow((61.1, y), (62.8, y))
        c.arrow((73.4, y), (75.6, {"private_f": 19.0, "shared": 26.0, "synergy": 28.5, "private_o": 35.5}[name]))
    c.box(75.6, 15.2, 9.6, 24.4, "Discount by\nreliability,\n\nadd, shared\nonly once,\n\ndiscount by\nconflict")
    c.box(75.6, 44.4, 9.6, 6.4, "Quality,\nuncertainty")
    c.arrow((80.4, 44.4), (80.4, 39.6))

    # answers
    c.arrow((85.2, 27.4), (87.7, 27.4))
    c.box(87.7, 20.6, 11.4, 13.6, "Fused answer:\nDR, DME,\nuncertainty,\nreferral", "white", BLUE)
    c.box(87.7, 7.2, 11.4, 6.2, "Fundus only", light["fundus"])
    c.box(87.7, 41.4, 11.4, 6.2, "OCT only", light["oct"])
    c.arrow((92.6, 20.6), (92.6, 13.4), ORANGE, dashed=True)
    c.arrow((92.6, 34.2), (92.6, 41.4), ORANGE, dashed=True)
    c.note(93.5, 17.0, "MMRD", ORANGE, "left")
    c.note(93.5, 37.8, "MMRD", ORANGE, "left")
    return c.fig


# ---------------------------------------------------------------- fusion rule


def opinions(private_f, private_o, shared_f, shared_o, trust, available) -> tuple[np.ndarray, float]:
    """Belief in no DME and DME and the uncertainty of the fundus, the OCT and the fused opinion."""
    space = SPACES["dme"]
    evidence = [torch.tensor([e], dtype=torch.float32) for e in (private_f, private_o, shared_f, shared_o)]
    fused = combine_evidence(*evidence, torch.zeros(1, space.num_classes), torch.tensor([trust]), torch.tensor([available]), decision=space.decision)
    rows = []
    for opinion in (fused.fundus, fused.oct, fused.full):
        belief = aggregate(opinion.alpha - 1.0, space.decision)[0] / opinion.alpha.sum()
        rows.append([*belief.tolist(), float(opinion.uncertainty[0])])
    return np.array(rows), float(fused.conflict[0])


def fusion_cases() -> plt.Figure:
    """Constructed evidence in five situations; the bars are computed by the fusion code of the network."""
    none, weak, some = [0.0] * 5, [0.0, 1.0, 3.0, 0.0, 0.0], [0.0, 2.0, 5.0, 0.0, 0.0]
    strong, healthy = [0.0, 2.0, 16.0, 0.0, 0.0], [30.0, 0.0, 0.0, 1.0, 1.0]
    cases = [
        ("Agreement", opinions(some, some, weak, weak, [0.9, 0.95], [1.0, 1.0])),
        ("Same finding\ntwice", opinions(none, none, strong, strong, [0.95, 0.95], [1.0, 1.0])),
        ("OCT missing", opinions(some, some, weak, weak, [0.9, 0.95], [1.0, 0.0])),
        ("Unreliable\nfundus", opinions(healthy, strong, none, weak, [0.15, 0.95], [1.0, 1.0])),
        ("Contradiction", opinions(healthy, [2.0 * v for v in strong], none, none, [0.98, 0.98], [1.0, 1.0])),
    ]
    fig, axes = plt.subplots(1, len(cases), figsize=(TWO, 1.9), sharey=True)
    for ax, (title, (rows, conflict)) in zip(axes, cases):
        bottom = np.zeros(3)
        for k, colour in enumerate((AQUA, ORANGE, "#d9d9d9")):
            ax.bar(range(3), rows[:, k], 0.68, bottom=bottom, color=colour, edgecolor="white", linewidth=0.8)
            for x, (value, base) in enumerate(zip(rows[:, k], bottom)):
                if value >= 0.12:
                    ax.text(x, base + value / 2, f"{value:.2f}", ha="center", va="center", fontsize=7, color=INK)
            bottom += rows[:, k]
        ax.set_xticks(range(3), ["Fundus", "OCT", "Fused"], fontsize=7)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel(f"$\\kappa$ = {1 - conflict:.2f}", fontsize=7.5)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=n) for c, n in ((AQUA, "belief in no DME"), (ORANGE, "belief in DME"), ("#d9d9d9", "uncertainty"))]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, fontsize=7, handlelength=1.0, handleheight=0.8)
    return fig


def main(cfg: dict) -> None:
    folder: Path = resolve(cfg["paths"]["results"]).parent / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    save(label_sets(), folder, "label_sets")
    save(architecture(cfg), folder, "architecture")
    save(fusion_cases(), folder, "fusion_cases")
    print(f"method figures in {folder}")


if __name__ == "__main__":
    main(config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))[1])
