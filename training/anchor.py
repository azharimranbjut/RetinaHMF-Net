"""Synergy anchor of FOCUS (Zeng et al., AAAI 2027), the only published model with a network of its own on the pixels.

    python -I run.py training.anchor        # once, after training.extract_tokens and the two trainings below

FOCUS trains a small multimodal network from scratch with the labels, freezes it and uses its joint
feature as a view of the eye that the frozen encoders cannot give. Here this anchor has a ResNet-18
for each modality and concatenates their features. Like every other method it learns from the unpaired
images of stage 1 first, once for all folds (``training.pretrain --name fundus_scratch`` and
``oct_scratch``), and then in every run jointly, from pixels, on the same patients and for the same
number of steps as the fusion of the other methods.

The fusion of FOCUS reads cached tokens, so that the frozen anchor has to see the very images that
these tokens were made of. ``build_views`` repeats the augmentation of training/extract_tokens.py with
its random numbers and stores the images. ``AnchoredTokens`` then appends the anchor vector of every
image to its tokens.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from models.build import build_model, count_parameters, stage1_encoder
from training.engine import autocast, fit
from training.retina_dataset import COMPLETE, MODALITIES, Condition, PixelSource, RetinaStore, TokenSource
from training.transforms import MEAN, STD
from utils.common import get_device, seed_everything
from utils.config import apply_overrides, config_from_args, resolve

# The anchor is the end-to-end network with concatenation, but its encoders start from random weights before stage 1.
ANCHOR = {
    "model.fusion": "concat", "model.evidential": False, "model.split": False, "loss.kd": 0.0, "loss.quality": 0.0,
    "model.fundus_backbone": "resnet18", "model.oct_backbone": "resnet18", "model.pretrained": False,
    "model.init": "unimodal", "model.stage1": "_scratch", "train.encoder": "finetune", "train.lr_encoder": 1.0e-4,
}


def jobs_of(cfg: dict, info: dict[str, np.ndarray]) -> list[tuple[np.ndarray, int, Condition | None]]:
    """Images, view and condition of every job of extract_tokens.extract, in its order. A training view has no condition."""
    severity = cfg["evaluation"]["severity"]
    clean = [(np.flatnonzero(info["clean"] >= 0), 0, COMPLETE)]
    degraded = [
        (np.flatnonzero(info[c] >= 0), 0, Condition(c, fundus_severity=severity, oct_severity=severity, corruption=c)) for c in ("seen", "unseen")
    ]
    return clean + degraded + [(np.flatnonzero(info["views"] > v), v, None) for v in range(int(info["views"].max(initial=0)))]


def to_uint8(x: torch.Tensor, kind: str) -> np.ndarray:
    """Undo the normalisation; OCT images have three equal channels."""
    mean, std = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    x = ((x.float() * std + mean) * 255.0).round().clamp(0, 255).to(torch.uint8)
    return (x.permute(0, 2, 3, 1) if kind == "fundus" else x[:, 0]).cpu().numpy()


def normalised(images: torch.Tensor, kind: str) -> torch.Tensor:
    """uint8 images of the cache as network inputs (N, 3, S, S)."""
    x = images.permute(0, 3, 1, 2) if kind == "fundus" else images[:, None].expand(-1, 3, -1, -1)
    mean, std = (torch.tensor(v, device=images.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (x.float() / 255.0 - mean) / std


def view_file(cfg: dict, kind: str):
    return resolve(cfg["paths"]["cache"]) / f"views_{kind}.npy"


@torch.no_grad()
def build_views(cfg: dict, kind: str, log=print) -> None:
    """Store the images behind every row of tokens_<kind>.npy (about 7 GB for both modalities)."""
    device, started = get_device(), time.time()
    seed_everything(cfg["seed"])
    source = PixelSource(cfg, device, cfg["seed"])  # the generator of the augmentation starts as in extract
    with np.load(resolve(cfg["paths"]["cache"]) / f"tokens_{kind}.npz") as file:
        info = dict(file)
    size, target = cfg["data"][f"{kind}_size"], view_file(cfg, kind)
    shape = (len(info["quality"]), size, size, 3) if kind == "fundus" else (len(info["quality"]), size, size)
    tmp = target.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    rng = np.random.default_rng(cfg["seed"])
    with tqdm(total=len(out), desc=f"{kind} views", mininterval=10) as bar:
        for images, view, condition in jobs_of(cfg, info):
            for start in range(0, len(images), cfg["tokens"]["batch"]):
                chunk = images[start : start + cfg["tokens"]["batch"]]
                x, _ = source.load(kind, chunk, rng if condition is None else None, condition or COMPLETE)
                first = info["train"] if condition is None else info[{"complete": "clean"}.get(condition.name, condition.name)]
                out[first[chunk] + view] = to_uint8(x, kind)
                bar.update(len(chunk))
    out.flush()
    del out
    tmp.replace(target)
    own, other = check_views(cfg, kind)
    log(f"{kind}: {shape[0]} images, {time.time() - started:.0f} s; relative difference of the tokens {own:.4f}, of another view {other:.4f}")
    if own > 0.1 * other:
        target.unlink()
        raise RuntimeError(f"the stored {kind} images are not those of the tokens")


@torch.no_grad()
def check_views(cfg: dict, kind: str, count: int = 256) -> tuple[float, float]:
    """Median relative difference between the cached tokens and tokens of the stored images, and of a different training view."""
    device = get_device()
    encoder = stage1_encoder(cfg, kind).to(device, memory_format=torch.channels_last).eval()
    tokens = np.load(resolve(cfg["paths"]["cache"]) / f"tokens_{kind}.npy", mmap_mode="r")
    images = np.load(view_file(cfg, kind), mmap_mode="r")
    with np.load(resolve(cfg["paths"]["cache"]) / f"tokens_{kind}.npz") as file:
        views, train = file["views"], file["train"]
    chosen = np.random.default_rng(0).permutation(np.flatnonzero(views > 1))[:count]
    rows = np.sort(np.concatenate([train[chosen], train[chosen] + 1]))
    with autocast(device):
        z = torch.cat([encoder(normalised(torch.from_numpy(images[r]).to(device), kind)).float().cpu() for r in np.array_split(rows, 8)])
    cached = torch.from_numpy(tokens[rows]).float()
    size = cached.flatten(1).norm(dim=1)
    own = ((z - cached).flatten(1).norm(dim=1) / size).median().item()
    pairs = torch.arange(len(rows)).view(-1, 2)  # two views of the same image are neighbours
    other = ((z[pairs[:, 1]] - cached[pairs[:, 0]]).flatten(1).norm(dim=1) / size[pairs[:, 0]]).median().item()
    return own, other


@torch.no_grad()
def image_vectors(anchor: torch.nn.Module, cfg: dict, device: torch.device, batch: int = 256) -> dict[str, np.ndarray]:
    """Mean token of every stored image after the projection of the anchor: all that its fusion needs of an image."""
    out, encoder = {}, anchor.encoder
    for kind, network, proj in (("fundus", encoder.fundus_encoder, encoder.fundus_proj), ("oct", encoder.oct_encoder, encoder.oct_proj)):
        images = np.load(view_file(cfg, kind), mmap_mode="r")
        parts = []
        for start in range(0, len(images), batch):
            x = torch.from_numpy(images[start : start + batch].copy()).pin_memory().to(device, non_blocking=True)
            with autocast(device):
                z = encoder._encode(network, proj, normalised(x, kind), torch.ones(len(x), dtype=torch.bool, device=device))
            parts.append(z.float().mean(1))
        out[kind] = torch.cat(parts).cpu().numpy()
    return out


class AnchoredTokens(TokenSource):
    """Cached tokens with one more token per image, which holds the vector of the anchor in its first dimensions."""

    def __init__(self, base: TokenSource, vectors: dict[str, np.ndarray]) -> None:
        self.device, self.tokens, self.table, self.vectors = base.device, base.tokens, base.table, vectors

    def shape(self, kind: str) -> tuple[int, ...]:
        count, dim = self.tokens[kind].shape[1:]
        return (count + 1, dim)

    def read(self, kind: str, row: np.ndarray) -> np.ndarray:
        tokens = super().read(kind, row)
        extra = np.zeros((len(row), 1, tokens.shape[-1]), tokens.dtype)
        extra[:, 0, : self.vectors[kind].shape[1]] = self.vectors[kind][row]
        return np.concatenate([tokens, extra], 1)


def anchored(cfg: dict, store: RetinaStore, tokens: TokenSource, log=print) -> tuple[AnchoredTokens, torch.nn.Module, dict]:
    """Train the anchor of one run and return a token source that carries its vectors, the anchor and its training report."""
    settings = apply_overrides(cfg, ANCHOR)
    anchor, info = fit(settings, store, build_model(settings), PixelSource(settings, tokens.device, settings["seed"]), log)
    started = time.time()
    vectors = image_vectors(anchor, settings, tokens.device)
    return AnchoredTokens(tokens, vectors), anchor, info | {"vector_seconds": time.time() - started, "parameters": count_parameters(anchor)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="only compare the stored images with the tokens")
    arguments, config = config_from_args(parser)
    for modality in MODALITIES:
        if arguments.check:
            print(modality, "relative difference own view %.4f, other view %.4f" % check_views(config, modality))
        elif not view_file(config, modality).exists():
            build_views(config, modality)
