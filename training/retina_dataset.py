"""Unified access to paired, fundus-only and OCT-only records.

One manifest row is one clinical observation of an eye. The images behind a row come
from one of two sources with the same interface:

    PixelSource   uint8 images, augmented on the GPU       (training the encoders)
    TokenSource   cached tokens of the frozen encoders     (training the fusion)

Both read memory-mapped arrays, so no worker processes are needed.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from losses.label_space import DME_BINARY, DR_THREE, SPACES, Partition, view_label
from training.transforms import SEEN, UNSEEN, Augmenter
from utils.config import resolve

MODALITIES = ("fundus", "oct")


@dataclass(frozen=True)
class Condition:
    """Test-time input condition for the robustness experiments."""

    name: str = "complete"
    fundus: bool = True
    oct: bool = True
    fundus_severity: float = 0.0
    oct_severity: float = 0.0
    corruption: str = "seen"

    def severity(self, kind: str) -> float:
        return self.fundus_severity if kind == "fundus" else self.oct_severity


COMPLETE = Condition()


def in_primary_population(stratum: pd.Series, cfg: dict) -> np.ndarray:
    """Paired eyes from the block of records that mixes healthy and diseased eyes; other datasets have no strata."""
    return ((stratum == "") | (stratum == cfg["evaluation"]["primary_stratum"])).to_numpy()


class RetinaStore:
    """Manifest, labels and patient-level splits."""

    def __init__(self, cfg: dict) -> None:
        self.table = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False)
        self.max_slices, self.max_slices_eval = cfg["data"]["max_slices"], cfg["data"]["max_slices_eval"]
        self.fundus_versions = {
            version: pd.to_numeric(self.table[column], errors="coerce").fillna(-1).astype(int).to_numpy()
            for version, column in (("matched", "fundus_index"), ("whole", "fundus_whole_index"))
        }
        self.use_photographs(cfg["data"]["wide_field"])
        self.oct_indices = [
            np.array([int(i) for i in cell.split("|")]) if cell else np.empty(0, int) for cell in self.table["oct_indices"]
        ]
        self.has_image = np.stack([self.fundus_index >= 0, np.array([len(s) > 0 for s in self.oct_indices])], 1)
        self.labels = {
            name: np.stack([space.encode(v) for v in self.table[name]]) for name, space in SPACES.items()
        }
        # Which partitions the annotation scheme of a row's dataset resolves, see LabelSpace.scheme.
        dataset = self.table["dataset"].to_numpy()
        self.schemes = {name: np.zeros((len(dataset), len(space.partitions)), dtype=bool) for name, space in SPACES.items()}
        for name, space in SPACES.items():
            for one in np.unique(dataset):
                self.schemes[name][dataset == one] = space.scheme(self.labels[name][dataset == one])
        self.patient, _ = pd.factorize(self.table["dataset"] + "/" + self.table["patient_id"])
        self.label_code, _ = pd.factorize(self.table["dr"] + "/" + self.table["dme"])
        dr, dme = self.view("dr", DR_THREE), self.view("dme", DME_BINARY)
        self.label_key = np.where((dr >= 0) & (dme >= 0), dr * 2 + dme, -1)
        self.fixed_split = self.table["split"].to_numpy().copy()
        self.primary = in_primary_population(self.table["stratum"], cfg)

    def use_photographs(self, version: str) -> None:
        """Which version of the wide-field photographs is read: "matched" (central part) or "whole"."""
        self.fundus_index = self.fundus_versions[version]

    def use_fold(self, fold: int, folds: int) -> None:
        """Cross-validation on the paired eyes: fold k is tested, fold k+1 validates, the rest trains.

        The column ``fold`` is assigned per patient by preprocessing/build_manifest.py.
        Rows without a fold keep the split written in the manifest.
        """
        number = pd.to_numeric(self.table["fold"], errors="coerce").to_numpy()
        split = np.where(number == fold, "test", np.where(number == (fold + 1) % folds, "val", "train"))
        self.table["split"] = np.where(np.isnan(number), self.fixed_split, split)

    def view(self, task: str, partition: Partition) -> np.ndarray:
        """Label of every row in a reporting view, -1 where the label does not resolve it."""
        return view_label(self.labels[task], partition)

    def select(self, role: str | None = None, split: str | None = None, dataset: str | None = None) -> np.ndarray:
        keep = np.ones(len(self.table), dtype=bool)
        for column, value in (("role", role), ("split", split), ("dataset", dataset)):
            if value is not None:
                keep &= (self.table[column] == value).to_numpy()
        return np.flatnonzero(keep)

    def validation_rows(self) -> np.ndarray:
        """Paired eyes that set temperature and thresholds: the validation fold of the primary population."""
        rows = self.select("paired", "val")
        return rows[self.primary[rows]]

    def slices(self, row: int, rng: np.random.Generator | None) -> np.ndarray:
        """A random subset of the B-scans when training, evenly spread ones otherwise."""
        index = self.oct_indices[row]
        limit = self.max_slices_eval if rng is None else self.max_slices
        if len(index) <= limit:
            return index
        if rng is not None:
            return np.sort(rng.choice(index, limit, replace=False))
        return index[np.linspace(0, len(index) - 1, limit).round().astype(int)]

    def batch(
        self,
        rows: np.ndarray,
        source: PixelSource | TokenSource,
        rng: np.random.Generator | None = None,
        condition: Condition = COMPLETE,
        modalities: tuple[str, ...] = MODALITIES,
        weight: float = 1.0,
    ) -> dict:
        """Load and collate; ``rng`` switches training behaviour on, ``weight`` is that of every label in the loss.

        Which rows have an image is decided on the CPU, and no copy waits for the GPU. When several
        processes share the GPU, every wait costs a turn of the others.
        """
        device, n = source.device, len(rows)
        put = lambda x: torch.from_numpy(x).to(device, non_blocking=True)
        has_f = self.has_image[rows, 0] & condition.fundus & ("fundus" in modalities)
        use_oct = condition.oct and "oct" in modalities
        slices = [self.slices(r, rng) if use_oct else np.empty(0, int) for r in rows]
        width = max(1, max((len(s) for s in slices), default=1))
        available = np.stack([has_f, np.array([len(s) > 0 for s in slices])], 1)
        slice_mask = np.stack([np.arange(width) < len(s) for s in slices])

        out = {
            "shown": torch.from_numpy(available),  # stays on the CPU, says the same as "available"
            "available": put(available.astype(np.float32)),
            "slice_mask": put(slice_mask),
            "fundus": torch.zeros(n, *source.shape("fundus"), device=device),
            "oct": torch.zeros(n, width, *source.shape("oct"), device=device),
            "quality": torch.ones(n, 2, device=device),
            "weight": torch.full((n,), weight, device=device),
            "patient": put(self.patient[rows]),
            "label_key": put(self.label_key[rows]),
        }
        out |= {name: put(y[rows]) for name, y in self.labels.items()}
        out |= {f"{name}_scheme": put(s[rows]) for name, s in self.schemes.items()}

        if has_f.any():
            place = put(np.flatnonzero(has_f))
            out["fundus"][place], out["quality"][place, 0] = source.load("fundus", self.fundus_index[rows[has_f]], rng, condition)
        if available[:, 1].any():
            place, total = put(np.flatnonzero(slice_mask)), torch.zeros(n * width, device=device)
            out["oct"].flatten(0, 1)[place], total[place] = source.load("oct", np.concatenate(slices), rng, condition)
            count = put(slice_mask.sum(1))
            out["quality"][:, 1] = torch.where(count > 0, total.view(n, width).sum(1) / count.clamp_min(1), 1.0)
        return out


class PixelSource:
    """Reads uint8 images written by preprocessing/build_cache.py and augments them on the GPU."""

    half_precision = True
    recordable = False  # the encoders leave out absent images, so every step has other GPU operations

    def __init__(self, cfg: dict, device: torch.device, seed: int = 0) -> None:
        d = cfg["data"]
        cache = resolve(cfg["paths"]["cache"])
        self.device = device
        self.augmenter = Augmenter(d["fundus_size"], d["oct_size"], device, seed, d["degrade_prob"])
        self.images = {
            kind: np.load(cache / f"{kind}.npy", mmap_mode="r") for kind in MODALITIES if (cache / f"{kind}.npy").exists()
        }

    def shape(self, kind: str) -> tuple[int, ...]:
        return (3, self.augmenter.size[kind], self.augmenter.size[kind])

    def unpaired_rows(self, store: RetinaStore, role: str) -> np.ndarray:
        """End-to-end training may use every unpaired training image."""
        return np.concatenate([store.select(role, split) for split in ("train", "fuse")])

    def load(
        self, kind: str, index: np.ndarray, rng: np.random.Generator | None, condition: Condition = COMPLETE
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = torch.from_numpy(self.images[kind][index])
        raw = raw.permute(0, 3, 1, 2) if kind == "fundus" else raw[:, None]
        severity = condition.severity(kind)
        if rng is None and severity > 0:
            types = (SEEN if condition.corruption == "seen" else UNSEEN)[kind]
            image = self.augmenter.degraded(raw, kind, severity, types)
            return image, torch.full((len(image),), 1.0 - severity, device=self.device)
        return self.augmenter(raw, kind, train=rng is not None)


class TokenSource:
    """Reads tokens written by training/extract_tokens.py.

    Every image has one clean view, several training views (augmented, some degraded
    with a known severity) and, if it can be tested, one view per corruption family.
    """

    half_precision = False
    recordable = True  # see training/recorded_step.py

    def __init__(self, cfg: dict, device: torch.device) -> None:
        cache = resolve(cfg["paths"]["cache"])
        self.device = device
        self.tokens, self.table = {}, {}
        for kind in MODALITIES:
            self.tokens[kind] = np.load(cache / f"tokens_{kind}.npy", mmap_mode="r")
            with np.load(cache / f"tokens_{kind}.npz") as info:
                self.table[kind] = dict(info)
        last = pd.read_csv(resolve(cfg["paths"]["manifest"]), usecols=["fundus_whole_index"])["fundus_whole_index"].max()
        if last >= len(self.table["fundus"]["views"]):
            raise ValueError("the fundus tokens are older than the manifest, run training.extract_tokens again")

    @property
    def dims(self) -> dict[str, int]:
        return {kind: tokens.shape[-1] for kind, tokens in self.tokens.items()}

    def shape(self, kind: str) -> tuple[int, ...]:
        return self.tokens[kind].shape[1:]

    def read(self, kind: str, row: np.ndarray) -> np.ndarray:
        """Token grids of the given cache rows (N, tokens, C)."""
        return self.tokens[kind][row]

    def unpaired_rows(self, store: RetinaStore, role: str) -> np.ndarray:
        """Cached rows of the split "fuse", whose patients the encoders were never fitted on.

        Tokens of images from stage 1 would look more decisive than those of new eyes and
        would teach the fusion stage a reliability that does not hold at test time.
        """
        rows = store.select(role, "fuse")
        index = store.fundus_index[rows] if role == "fundus" else np.array([store.oct_indices[r][0] for r in rows], int)
        return rows[self.table[role]["train"][index] >= 0]

    def load(
        self, kind: str, index: np.ndarray, rng: np.random.Generator | None, condition: Condition = COMPLETE
    ) -> tuple[torch.Tensor, torch.Tensor]:
        info = self.table[kind]
        if rng is not None:
            row = info["train"][index] + rng.integers(0, np.maximum(info["views"][index], 1))
        elif condition.severity(kind) > 0:
            row = info[condition.corruption][index]
        else:
            row = info["clean"][index]
        if (row < 0).any():
            raise KeyError(f"no cached {kind} tokens for this use; run training.extract_tokens again")
        tokens, quality = torch.from_numpy(self.read(kind, row)), torch.from_numpy(info["quality"][row])
        if self.device.type == "cuda":
            tokens = tokens.pin_memory()  # so that the copy runs beside the calculations
        return tokens.to(self.device, non_blocking=True).float(), quality.to(self.device, non_blocking=True).float()


class BalancedBatches:
    """Infinite sampler that softens class imbalance with weights count ** -power."""

    def __init__(self, rows: np.ndarray, label: np.ndarray, batch_size: int, power: float, seed: int) -> None:
        self.rows, self.batch_size = rows, batch_size
        self.rng = np.random.default_rng(seed)
        _, code = np.unique(label[rows], return_inverse=True)
        weight = np.bincount(code)[code].astype(float) ** -power
        self.prob = weight / weight.sum()

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            yield self.rows[self.rng.choice(len(self.rows), self.batch_size, p=self.prob, replace=len(self.rows) < self.batch_size)]


def concat_batches(batches: list[dict]) -> dict:
    """Join paired and unpaired batches; OCT bags are padded to the longest one."""
    width = max(b["oct"].shape[1] for b in batches)

    def pad(x: torch.Tensor) -> torch.Tensor:
        missing = width - x.shape[1]
        return torch.cat([x, x.new_zeros(x.shape[0], missing, *x.shape[2:])], 1) if missing else x

    return {key: torch.cat([pad(b[key]) if key in ("oct", "slice_mask") else b[key] for b in batches]) for key in batches[0]}
