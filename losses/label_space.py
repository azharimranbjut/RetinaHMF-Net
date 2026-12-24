"""Label spaces as partitions of one fine-grained space (contribution 1, HSL).

Every public dataset used here is a coarser view of one of two latent label spaces:

    dr    No DR < mild < moderate < severe NPDR < PDR           (ordered)
    dme   normal | DME, centre spared | DME, centre involved | CNV | drusen   (macular status)

An annotation is stored as the *set* of fine classes it still allows:

    five-class DR grade 3                        -> {3}
    "NPDR" in a three-class dataset              -> {1, 2, 3}
    "DME" in a binary or four-class OCT dataset  -> {centre spared, centre involved}
    "no DME" in a diabetic cohort                -> {normal, CNV, drusen}
    missing                                      -> the whole space

Each task owns a family of partitions of its fine classes. A label resolves a partition
if its whole label set falls inside one block. A dataset is scored on the partitions that
*every* label of its annotation scheme resolves (``LabelSpace.scheme``), so exact and
coarse datasets share a single loss and a missing label contributes exactly zero.

Scoring each sample on all partitions that its own label resolves looks natural but is
not a proper scoring rule. "No DR" resolves the cut {none, mild} | {moderate or worse},
"NPDR" does not. In a three-class dataset the two would be averaged over different
partitions, and the optimum moves away from the true probabilities (tests/test_losses.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
import torch

Partition = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class LabelSpace:
    name: str
    classes: tuple[str, ...]
    partitions: tuple[Partition, ...]
    decision: Partition           # classes between which a disagreement of the modalities matters
    ordinal: bool = False

    def __post_init__(self) -> None:
        for partition in (*self.partitions, self.decision):
            check_partition(partition, self.num_classes)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @cached_property
    def block_tensor(self) -> torch.Tensor:
        """(P, M, K) indicator tensor, zero-padded to the largest block count."""
        max_blocks = max(len(p) for p in self.partitions)
        blocks = torch.zeros(len(self.partitions), max_blocks, self.num_classes)
        for p, partition in enumerate(self.partitions):
            for m, block in enumerate(partition):
                blocks[p, m, list(block)] = 1.0
        return blocks

    def encode(self, label: object) -> np.ndarray:
        """Turn '3', '1|2|3', 3, 3.0, '' or NaN into a K-dim 0/1 label-set vector."""
        out = np.zeros(self.num_classes, dtype=np.float32)
        text = "" if label is None else str(label).strip()
        if text == "" or text.lower() == "nan":
            out[:] = 1.0
            return out
        for part in text.split("|"):
            index = int(float(part))
            if not 0 <= index < self.num_classes:
                raise ValueError(f"{self.name}: class index {index} is outside 0..{self.num_classes - 1}")
            out[index] = 1.0
        return out

    def scheme(self, label_sets: np.ndarray) -> np.ndarray:
        """Flags (P,) of the partitions that every label of one dataset resolves.

        Missing labels are ignored; a dataset without any label resolves nothing.
        """
        given = np.unique(label_sets[label_sets.min(1) == 0], axis=0)
        if len(given) == 0:
            return np.zeros(len(self.partitions), dtype=bool)
        return np.array([(view_label(given, partition) >= 0).all() for partition in self.partitions])


def check_partition(partition: Partition, num_classes: int) -> None:
    members = [c for block in partition for c in block]
    if sorted(members) != list(range(num_classes)):
        raise ValueError(f"{partition} is not a partition of 0..{num_classes - 1}")
    if len(partition) < 2:
        raise ValueError("a partition needs at least two blocks")


def finest(num_classes: int) -> Partition:
    return tuple((c,) for c in range(num_classes))


def ordinal_partitions(num_classes: int) -> tuple[Partition, ...]:
    """The finest partition followed by the K-1 ordinal cuts {<=k} | {>k}."""
    cuts = tuple(
        (tuple(range(0, k + 1)), tuple(range(k + 1, num_classes))) for k in range(num_classes - 1)
    )
    return (finest(num_classes), *cuts)


# Partitions in which results are reported. Each is a coarsening of the fine space.
DR_FIVE: Partition = finest(5)
DR_THREE: Partition = ((0,), (1, 2, 3), (4,))          # No DR | NPDR | PDR
DME_BINARY: Partition = ((0, 3, 4), (1, 2))             # no DME | DME
DME_CENTRE: Partition = ((0, 3, 4), (1,), (2,))         # no DME | centre spared | centre involved
OCT_FOUR: Partition = ((0,), (1, 2), (3,), (4,))        # Normal | DME | CNV | Drusen (OCT2017)

VIEWS: dict[str, Partition] = {
    "dr_five": DR_FIVE, "dr_three": DR_THREE, "dme_binary": DME_BINARY, "dme_centre": DME_CENTRE, "oct_four": OCT_FOUR,
}

SPACES: dict[str, LabelSpace] = {
    "dr": LabelSpace(
        "dr", ("No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "PDR"),
        (*ordinal_partitions(5), DR_THREE), DR_THREE, ordinal=True,  # DR_THREE scores the label "NPDR" directly
    ),
    "dme": LabelSpace(
        "dme", ("Normal", "DME, centre spared", "DME, centre involved", "CNV", "Drusen"),
        (finest(5), DME_BINARY, DME_CENTRE, OCT_FOUR), DME_BINARY,
    ),
}


@lru_cache(maxsize=None)
def _members(block: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Classes of a block as a tensor that stays on the device; a new copy in every call would wait for the GPU."""
    return torch.tensor(block, device=device)


def aggregate(values: torch.Tensor | np.ndarray, partition: Partition):
    """Sum probabilities or Dirichlet concentrations over the blocks of a partition."""
    if isinstance(values, torch.Tensor):
        return torch.stack([values[..., _members(block, values.device)].sum(-1) for block in partition], -1)
    return np.stack([values[..., list(block)].sum(-1) for block in partition], -1)


def view_label(label_set: np.ndarray, partition: Partition) -> np.ndarray:
    """Block index of each label set, or -1 where the label does not resolve the partition."""
    hit = aggregate(np.asarray(label_set), partition) > 0
    return np.where(hit.sum(-1) == 1, hit.argmax(-1), -1)
