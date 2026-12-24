"""Stage 2: run the frozen stage-1 encoders once and cache their tokens.

    python -I run.py training.extract_tokens

The encoders saw unpaired images only. Freezing them keeps the paired eyes out of the
representation, which the paired-data experiment needs, and turns a fusion run from
hours into seconds, so every comparison can use all folds and several seeds.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from tqdm import tqdm

from models.build import stage1_encoder
from training.engine import autocast
from training.retina_dataset import COMPLETE, MODALITIES, BalancedBatches, Condition, PixelSource, RetinaStore
from utils.common import get_device, seed_everything
from utils.config import config_from_args, resolve


def images_of(store: RetinaStore, rows: np.ndarray, kind: str) -> np.ndarray:
    """Indices of all images of one modality that belong to the given rows, both versions of a wide-field photograph included."""
    if kind == "fundus":
        index = np.concatenate([version[rows] for version in store.fundus_versions.values()])
        return np.unique(index[index >= 0])
    scans = [store.oct_indices[r] for r in rows]
    return np.unique(np.concatenate(scans)) if scans else np.empty(0, int)


def subsample(store: RetinaStore, rows: np.ndarray, limit: int, power: float, seed: int) -> np.ndarray:
    """Keep at most ``limit`` unpaired training rows, favouring rare labels."""
    if len(rows) <= limit:
        return rows
    prob = BalancedBatches(rows, store.label_code, 1, power, seed).prob
    return np.sort(np.random.default_rng(seed).choice(rows, limit, replace=False, p=prob))


def plan(store: RetinaStore, kind: str, count: int, cfg: dict) -> tuple[dict[str, np.ndarray], int]:
    """First cache row of every view group per image (-1 = not cached) and the total number of rows."""
    c, d = cfg["tokens"], cfg["data"]
    split, role = store.fixed_split, store.table["role"].to_numpy()
    trainable = store.table["fold"].to_numpy() != ""
    paired = role == "paired"
    fuse, dataset = np.flatnonzero((role == kind) & (split == "fuse")), store.table["dataset"].to_numpy()
    unpaired = np.concatenate([np.empty(0, int)] + [
        subsample(store, fuse[dataset[fuse] == name], c["max_unpaired"], d["balance_power"], cfg["seed"]) for name in np.unique(dataset[fuse])
    ])

    views = np.zeros(count, int)
    views[images_of(store, unpaired, kind)] = c["views_unpaired"]
    views[images_of(store, np.flatnonzero(paired & trainable), kind)] = c["views_paired"]
    tested = images_of(store, np.flatnonzero(paired), kind)
    clean = np.union1d(tested, images_of(store, np.flatnonzero((role == kind) & ~np.isin(split, ("train", "fuse", "val", "dev"))), kind))

    info, total = {"views": views}, 0
    for name, index in (("clean", clean), ("seen", tested), ("unseen", tested)):
        info[name] = np.full(count, -1)
        info[name][index] = total + np.arange(len(index))
        total += len(index)
    first = total + np.cumsum(views) - views
    info["train"] = np.where(views > 0, first, -1)
    return info, total + int(views.sum())


@torch.no_grad()
def extract(cfg: dict, kind: str, store: RetinaStore, log=print) -> None:
    device, started = get_device(), time.time()
    seed_everything(cfg["seed"])
    source = PixelSource(cfg, device, cfg["seed"])
    info, total = plan(store, kind, len(source.images[kind]), cfg)
    encoder = stage1_encoder(cfg, kind).to(device, memory_format=torch.channels_last).eval()
    severity = cfg["evaluation"]["severity"]
    conditions = {
        "clean": COMPLETE,
        **{c: Condition(c, fundus_severity=severity, oct_severity=severity, corruption=c) for c in ("seen", "unseen")},
    }

    folder = resolve(cfg["paths"]["cache"])
    target, quality, tokens = folder / f"tokens_{kind}.npy", np.ones(total, np.float32), None
    tmp = target.with_suffix(".tmp.npy")
    rng = np.random.default_rng(cfg["seed"])
    jobs = [(c, np.flatnonzero(info[c] >= 0), 0) for c in conditions]
    jobs += [("train", np.flatnonzero(info["views"] > v), v) for v in range(int(info["views"].max(initial=0)))]
    with tqdm(total=total, desc=f"{kind} tokens", mininterval=10) as bar:
        for name, images, view in jobs:
            for start in range(0, len(images), cfg["tokens"]["batch"]):
                chunk = images[start : start + cfg["tokens"]["batch"]]
                x, q = source.load(kind, chunk, rng if name == "train" else None, conditions.get(name, COMPLETE))
                with autocast(device):
                    z = encoder(x)
                if tokens is None:
                    tokens = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(total, *z.shape[1:]))
                rows = info[name][chunk] + view
                tokens[rows] = z.to(torch.float16).cpu().numpy()
                quality[rows] = q.cpu().numpy()
                bar.update(len(chunk))
    tokens.flush()
    size = tokens.nbytes / 2**30
    del tokens
    tmp.replace(target)
    np.savez(folder / f"tokens_{kind}.npz", quality=quality, **info)
    log(f"{kind}: {total} token grids, {size:.1f} GB, {time.time() - started:.0f} s")


if __name__ == "__main__":
    _, config = config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    data = RetinaStore(config)
    for modality in MODALITIES:
        extract(config, modality, data)
