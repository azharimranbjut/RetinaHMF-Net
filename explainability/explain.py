"""Where does the model look, and is the explanation faithful?

    python -I run.py explainability.explain

For every eye of the primary population four rankings of the image patches are compared:

    Grad-CAM               gradient-weighted features of the encoder
    integrated gradients   pixel attributions on the path from a blurred image, summed per patch
    attention              attention of the task queries, mean of the private and the shared stream
    random                 an order without information

A faithful ranking starts with the patches that the prediction depends on. Blurring them in
this order lowers the probability of the predicted class quickly (deletion), restoring them
in a blurred image raises it quickly (insertion). An explanation is worth showing only if it
beats the random order. Attention and evidence shares describe the computation of the model;
they are not causes of the disease.

Writes results/explainability/areas.csv (every eye), two figures in results/figures, and at the end
results/explainability/faithfulness.csv (means with intervals). The figures show the
explanation that was the most faithful one for the task and the kind of image. Their classes and
probabilities come from networks of one seed before the calibration.

    examples       eyes of the paired set with both images; ask its owners before you publish them
    explanations   single images of IDRiD and OCTDL, whose licence CC BY 4.0 allows printing
"""
from __future__ import annotations

import argparse
from functools import partial

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from evaluation.statistical_analysis import bootstrap_ci
from losses.label_space import VIEWS, aggregate
from models.build import build_model
from models.retinahmf import ModelOutput
from training.retina_dataset import MODALITIES, PixelSource, RetinaStore
from training.train_multimodal import run_folder
from utils.common import get_device
from utils.config import apply_overrides, config_from_args, resolve

VIEW = {"dr": VIEWS["dr_three"], "dme": VIEWS["dme_binary"]}
CLASSES = {"dr": ("no DR", "NPDR", "PDR"), "dme": ("no DME", "DME")}
METHODS = ("Grad-CAM", "integrated gradients", "attention", "random")
FRACTIONS = np.linspace(0, 1, 11)
PRINTABLE = (("idrid", "test", "fundus", "dr"), ("octdl", "external", "oct", "dme"))  # dataset, split, kind of image, task


def load_model(cfg: dict, name: str, device: torch.device) -> nn.Module:
    """The fusion network of a finished run behind the live stage-1 encoders."""
    state = torch.load(run_folder(cfg, name) / "model.pt", map_location="cpu", weights_only=True)
    model = build_model(state["config"])
    missing, unexpected = model.load_state_dict(state["model"], strict=False)
    if unexpected or any("_encoder.backbone" not in key for key in missing):
        raise RuntimeError(f"the checkpoint does not fit the model: {unexpected or missing}")
    return model.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)


class TokenTap:
    """Keeps the output of both encoders so that a gradient can be taken with respect to it."""

    def __init__(self, model: nn.Module) -> None:
        self.grid: dict[str, torch.Tensor] = {}
        for kind in MODALITIES:
            getattr(model.encoder, f"{kind}_encoder").register_forward_hook(partial(self._store, kind))

    def _store(self, kind: str, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self.grid[kind] = output if output.requires_grad else output.requires_grad_()


def class_probability(out: ModelOutput, task: str, target: torch.Tensor) -> torch.Tensor:
    return aggregate(out.tasks[task].full.prob, VIEW[task]).gather(1, target[:, None])[:, 0]


def log_odds(out: ModelOutput, task: str, target: torch.Tensor) -> torch.Tensor:
    p = class_probability(out, task, target).clamp(1e-6, 1 - 1e-6)
    return p.log() - (1 - p).log()


def blur(x: torch.Tensor) -> torch.Tensor:
    """Keeps colour and brightness but no structure finer than an eighth of the image."""
    flat = x.flatten(0, -4)
    return F.interpolate(F.adaptive_avg_pool2d(flat, 8), size=flat.shape[-2:], mode="bilinear", align_corners=False).view_as(x)


def present(batch: dict, kind: str) -> torch.Tensor:
    """(B, S) mask of the existing images; a fundus photograph counts as one slice."""
    return batch["slice_mask"] if kind == "oct" else batch["available"][:, :1] > 0


def integrated_gradients(model: nn.Module, batch: dict, kind: str, task: str, target: torch.Tensor, steps: int) -> torch.Tensor:
    """Attributions with the shape of the image; their sum is log-odds(image) - log-odds(blurred image)."""
    x, x0 = batch[kind], blur(batch[kind])
    total = torch.zeros_like(x)
    for k in range(steps):
        point = (x0 + (k + 0.5) / steps * (x - x0)).requires_grad_()
        total += torch.autograd.grad(log_odds(model(batch | {kind: point}), task, target).sum(), point)[0]
    return (x - x0) * total / steps


def patch_scores(
    model: nn.Module, tap: TokenTap, batch: dict, task: str, target: torch.Tensor, steps: int, rng: torch.Generator, kinds: tuple[str, ...] = MODALITIES
) -> dict:
    """{method: {modality: (B, S, N)}}: importance of every token-sized patch for the predicted class."""
    out = model(batch, return_attention=True)
    gradients = torch.autograd.grad(log_odds(out, task, target).sum(), [tap.grid[k] for k in kinds])
    grids = {k: (tap.grid[k].detach(), g) for k, g in zip(kinds, gradients)}
    scores: dict[str, dict[str, torch.Tensor]] = {m: {} for m in METHODS}
    for kind, (grid, gradient) in grids.items():
        mask, n = present(batch, kind), grid.shape[1]
        cam = grid.new_zeros(*mask.shape, n)
        cam[mask] = F.relu((grid * gradient.mean(1, keepdim=True)).sum(-1))
        pixel = integrated_gradients(model, batch, kind, task, target, steps).sum(-3).view(*mask.shape, *batch[kind].shape[-2:])
        side = round(n**0.5)
        scores["Grad-CAM"][kind] = cam
        scores["integrated gradients"][kind] = F.adaptive_avg_pool2d(pixel, side).flatten(2)
        streams = [v for k, v in out.attention.items() if k.startswith(f"{task}_{kind}_")]
        scores["attention"][kind] = torch.stack(streams).mean(0).detach().view(*mask.shape, n)
        scores["random"][kind] = torch.rand(cam.shape, device=cam.device, generator=rng)
    return scores


@torch.no_grad()
def curve(model: nn.Module, batch: dict, kind: str, score: torch.Tensor, task: str, target: torch.Tensor, insert: bool) -> torch.Tensor:
    """Probability of the predicted class (B, F) after the share F of the best patches was blurred or restored."""
    mask, (b, s, n) = present(batch, kind), score.shape
    flat = score.masked_fill(~mask[:, :, None], -torch.inf).flatten(1)
    rank = flat.argsort(1, descending=True).argsort(1)
    x, side = batch[kind], round(n**0.5)
    x0, steps = blur(x), []
    for fraction in FRACTIONS:
        chosen = rank < (fraction * n * mask.sum(1, keepdim=True)).round()
        area = F.interpolate(chosen.view(b, s, side, side).float(), size=x.shape[-2:], mode="nearest") > 0.5
        area = area[:, :, None] if kind == "oct" else area
        steps.append(class_probability(model(batch | {kind: torch.where(area == insert, x, x0)}), task, target))
    return torch.stack(steps, 1)


def explain_fold(cfg: dict, name: str, store: RetinaStore, source: PixelSource, steps: int, batch_size: int) -> tuple[pd.DataFrame, list[dict]]:
    """Areas under all curves for every test eye of one fold, and what the figure needs to show an eye."""
    store.use_fold(cfg["data"]["fold"], cfg["data"]["folds"])
    model, rng = load_model(cfg, name, source.device), torch.Generator(source.device).manual_seed(cfg["seed"])
    tap = TokenTap(model)
    rows = store.select("paired", "test")
    rows = rows[store.primary[rows]]
    areas, eyes = [], []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        batch = store.batch(chunk, source)
        with torch.no_grad():
            out = model(batch)
        cases = [{"row": int(r), "patient": int(store.patient[r])} for r in chunk]
        for task, view in VIEW.items():
            fused = out.tasks[task]
            prob = aggregate(fused.full.prob, view)
            target = prob.argmax(1)
            scores = patch_scores(model, tap, batch, task, target, steps, rng)
            for kind in MODALITIES:
                for method in METHODS:
                    for test in ("deletion", "insertion"):
                        p = curve(model, batch, kind, scores[method][kind], task, target, test == "insertion").cpu().numpy()
                        area = np.trapezoid(p, FRACTIONS, axis=1)
                        areas += [{"row": c["row"], "patient": c["patient"], "task": task, "modality": kind, "method": method,
                                   "test": test, "area": float(a)} for c, a in zip(cases, area)]
            for i, case in enumerate(cases):
                case[task] = {
                    "prob": prob[i].tolist(), "label": int(store.view(task, view)[case["row"]]), "conflict": float(fused.conflict[i]),
                    "uncertainty": float(fused.full.uncertainty[i]), "sources": fused.contributions[i].tolist(),
                    "maps": {m: {k: scores[m][k][i].cpu().numpy() for k in MODALITIES} for m in METHODS if m != "random"},
                }
        eyes += cases
    return pd.DataFrame(areas), eyes


def summarise(areas: pd.DataFrame, replicates: int = 1000) -> pd.DataFrame:
    """Mean area per method and its advantage over the random order, with patient-level intervals."""
    mean = lambda values, _: float(values.mean())
    rows = []
    for (task, kind, test), part in areas.groupby(["task", "modality", "test"]):
        table = part.pivot(index="row", columns="method", values="area")
        patient = part.drop_duplicates("row").set_index("row").loc[table.index, "patient"].to_numpy()
        sign = -1.0 if test == "deletion" else 1.0
        for method in METHODS:
            gain = sign * (table[method] - table["random"]).to_numpy()
            ci = bootstrap_ci(gain, np.zeros(len(gain)), patient, mean, replicates)
            rows.append({"task": task, "modality": kind, "test": test, "method": method, "eyes": len(table), "area": table[method].mean(),
                         "better_than_random": ci["estimate"], "low": ci["low"], "high": ci["high"]})
    return pd.DataFrame(rows)


def choose(eyes: list[dict]) -> list[tuple[str, dict]]:
    """Cases fixed by a rule, not picked by eye. An eye that fits two rules is shown once."""
    dme = lambda e: e["dme"]["prob"][1]
    known = [e for e in eyes if e["dme"]["label"] >= 0]
    rules = [
        ("DME, most certain hit", [e for e in known if e["dme"]["label"] == 1], dme),
        ("DME, worst miss", [e for e in known if e["dme"]["label"] == 1], lambda e: -dme(e)),
        ("No DME, worst false alarm", [e for e in known if e["dme"]["label"] == 0], dme),
        ("Strongest conflict", eyes, lambda e: e["dme"]["conflict"]),
    ]
    picked, seen = [], set()
    for title, candidates, key in rules:
        rest = [e for e in candidates if e["row"] not in seen]
        if rest:
            picked.append((title, max(rest, key=key)))
            seen.add(picked[-1][1]["row"])
    return picked


def most_faithful(table: pd.DataFrame) -> dict[tuple[str, str], str]:
    """The explanation that beats the random order most, mean of deletion and insertion, for (task, modality)."""
    mean = table[table["method"] != "random"].groupby(["task", "modality", "method"])["better_than_random"].mean()
    return {key: part.idxmax()[2] for key, part in mean.groupby(level=[0, 1])}


@torch.no_grad()
def answers(model: nn.Module, store: RetinaStore, source: PixelSource, rows: np.ndarray, kind: str, task: str, batch_size: int) -> list[dict]:
    """The answer for every image of a test set with one modality."""
    cases = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        out = model(store.batch(chunk, source)).tasks[task].full
        prob, label = aggregate(out.prob, VIEW[task]).tolist(), store.view(task, VIEW[task])[chunk]
        cases += [{"row": int(r), "kind": kind, "task": task, "prob": p, "label": int(y), "uncertainty": u}
                  for r, p, y, u in zip(chunk, prob, label, out.uncertainty.tolist())]
    return cases


def hit_and_errors(cases: list[dict]) -> list[tuple[str, dict]]:
    """Three cases fixed by rules: the clearest hit of the highest class and the largest error in each direction."""
    known = [c for c in cases if c["label"] >= 0]
    last = len(known[0]["prob"]) - 1
    excess = lambda c: float(np.dot(c["prob"], np.arange(last + 1))) - c["label"]  # expected minus reference level
    ill = [c for c in known if c["label"] == last]
    return [("Clearest hit", max(ill, key=lambda c: c["prob"][last])), ("Largest underestimation", min(known, key=excess)), ("Largest overestimation", max(known, key=excess))]


def printable_cases(
    cfg: dict, name: str, store: RetinaStore, source: PixelSource, shown: dict, steps: int, batch_size: int, sets: tuple = PRINTABLE
) -> list[tuple[str, dict]]:
    """Three images of every set in ``sets`` with the patches behind their answers; ``shown`` names the explanation."""
    model = load_model(cfg, name, source.device)
    tap, rng, cases = TokenTap(model), torch.Generator(source.device).manual_seed(cfg["seed"]), []
    for dataset, split, kind, task in sets:
        picked = hit_and_errors(answers(model, store, source, store.select(split=split, dataset=dataset), kind, task, batch_size))
        batch = store.batch(np.array([c["row"] for _, c in picked]), source)
        target = torch.tensor([int(np.argmax(c["prob"])) for _, c in picked], device=source.device)
        maps = patch_scores(model, tap, batch, task, target, steps, rng, (kind,))[shown[task, kind]][kind]
        for (_, case), heat in zip(picked, maps):
            case["map"] = heat[0].cpu().numpy()
        cases += picked
    return cases


def overlay(ax, picture: np.ndarray, heat: np.ndarray) -> None:
    """The image below its patch scores, from transparent for zero and below to blue for the highest score."""
    from experiments.make_figures import BLUE

    side = round(len(heat) ** 0.5)
    grid = torch.from_numpy(heat.reshape(1, 1, side, side)).float()
    heat = F.interpolate(grid.clamp_min(0), size=picture.shape[:2], mode="bilinear", align_corners=False)[0, 0].numpy()
    colour = np.array([int(BLUE[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    ax.imshow(picture, cmap="gray" if picture.ndim == 2 else None)
    ax.imshow(np.dstack([np.broadcast_to(colour, (*heat.shape, 3)), 0.65 * heat / max(heat.max(), 1e-9)]))


def draw_printable(cases: list[tuple[str, dict]], store: RetinaStore, source: PixelSource, across: int = 3):
    """Per case: the image, the patches that supported the answer, and the answer beside the reference."""
    from experiments.make_figures import MUTED, TWO, plt

    rows = len(cases) // across
    fig = plt.figure(figsize=(TWO, 1.62 * rows))
    grid = fig.add_gridspec(2 * rows, 2 * across, height_ratios=[1, 0.24] * rows)
    for i, (title, case) in enumerate(cases):
        r, c = 2 * (i // across), 2 * (i % across)
        plain, marked, words = fig.add_subplot(grid[r, c]), fig.add_subplot(grid[r, c + 1]), fig.add_subplot(grid[r + 1, c : c + 2])
        index = store.fundus_index[case["row"]] if case["kind"] == "fundus" else store.slices(case["row"], None)[0]
        picture = source.images[case["kind"]][index]
        plain.imshow(picture, cmap="gray" if case["kind"] == "oct" else None)
        overlay(marked, picture, case["map"])
        names, best = CLASSES[case["task"]], int(np.argmax(case["prob"]))
        plain.set_title(f"({'abcdefghij'[i]}) {title}", fontsize=7.5)
        words.text(0, 1, f"Answer: {names[best]} ({case['prob'][best]:.2f}), uncertainty {case['uncertainty']:.2f}\nReference: {names[case['label']]}",
                   transform=words.transAxes, va="top", fontsize=7, color=MUTED, in_layout=False)
        for ax in (plain, marked, words):
            ax.axis("off")
    return fig


def draw(cases: list[tuple[str, dict]], store: RetinaStore, source: PixelSource, shown: dict):
    """Per case: both images, the patches that supported the predicted class, and the numbers behind it."""
    from experiments.make_figures import MUTED, TWO, plt

    fig, axes = plt.subplots(len(cases), 5, figsize=(TWO, 1.45 * len(cases)), width_ratios=[1, 1, 1, 1, 1.25], squeeze=False)
    for line, (title, case) in zip(axes, cases):
        row, slices = case["row"], store.slices(case["row"], None)
        fundus_map, oct_maps = (case[t]["maps"][shown[t, k]][k] for t, k in (("dr", "fundus"), ("dme", "oct")))
        scan = int(np.maximum(oct_maps[: len(slices)], 0).sum(1).argmax())  # the B-scan that mattered most
        pictures = (("fundus", source.images["fundus"][store.fundus_index[row]], fundus_map[0]), ("oct", source.images["oct"][slices[scan]], oct_maps[scan]))
        for m, (kind, picture, heat) in enumerate(pictures):
            line[2 * m].imshow(picture, cmap="gray" if kind == "oct" else None)
            overlay(line[2 * m + 1], picture, heat)
        for ax in line:
            ax.axis("off")
        line[0].set_title(title)
        text = []
        for task, label in (("dr", "DR"), ("dme", "DME")):
            c = case[task]
            best, known = int(np.argmax(c["prob"])), c["label"] >= 0
            text += [f"{label}: {CLASSES[task][best]} ({c['prob'][best]:.2f}), true: {CLASSES[task][c['label']] if known else 'not graded'}",
                     f"   uncertainty {c['uncertainty']:.2f}, conflict {c['conflict']:.2f}"]
            total = max(sum(c["sources"]), 1e-9)
            text.append("   evidence: " + ", ".join(f"{s} {100 * v / total:.0f}%" for s, v in zip(("fundus", "OCT", "shared", "joint"), c["sources"])))
        line[4].text(0.0, 0.5, "\n".join(text), va="center", fontsize=5.8, color=MUTED, transform=line[4].transAxes)
    for ax, title in zip(axes[0][1:4], ("DR map", "OCT", "DME map")):
        ax.set_title(title, fontweight="normal")
    return fig


def main(cfg: dict, name: str, steps: int, batch_size: int) -> pd.DataFrame:
    from experiments.make_figures import save

    store, source = RetinaStore(cfg), PixelSource(cfg, get_device())
    parts, eyes = [], []
    for fold in range(cfg["data"]["folds"]):
        areas, cases = explain_fold(apply_overrides(cfg, {"data.fold": fold}), name, store, source, steps, batch_size)
        parts.append(areas)
        eyes += cases
        print(f"fold {fold}: {len(cases)} eyes explained", flush=True)
    root = resolve(cfg["paths"]["results"]).parent
    for folder in ("explainability", "figures"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    pd.concat(parts).to_csv(root / "explainability" / "areas.csv", index=False)
    result = summarise(pd.concat(parts))
    shown = most_faithful(result)
    save(draw(choose(eyes), store, source, shown), root / "figures", "examples")
    single = printable_cases(apply_overrides(cfg, {"data.fold": 0}), name, store, source, shown, steps, batch_size)
    save(draw_printable(single, store, source), root / "figures", "explanations")
    result.to_csv(root / "explainability" / "faithfulness.csv", index=False)  # the proof for experiments.reproduce comes last
    print(result.round(3).to_string(index=False))
    print("the figures show", ", ".join(f"{method} for {task} ({kind})" for (task, kind), method in shown.items()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="retinahmf", help="a finished run that saved its checkpoint")
    parser.add_argument("--steps", type=int, default=16, help="points on the path of integrated gradients")
    parser.add_argument("--batch", type=int, default=16)
    arguments, config = config_from_args(parser)
    main(config, arguments.name, arguments.steps, arguments.batch)
