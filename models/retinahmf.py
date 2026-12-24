"""RetinaHMF-Net: heterogeneous multimodal fusion network for joint DR and DME."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

from .backbone import DualEncoder, Tokens
from .pathology_disentanglement import SharedPrivateSplit
from .uncertainty_fusion import EvidenceFusion, FusedTask


@dataclass
class ModelOutput:
    tasks: dict[str, FusedTask]
    quality: torch.Tensor | None = None                     # (B, 2) in (0, 1)
    embeddings: dict[str, torch.Tensor] = field(default_factory=dict)
    attention: dict[str, torch.Tensor] = field(default_factory=dict)
    losses: dict[str, torch.Tensor] = field(default_factory=dict)  # terms of a published model, only during training


class TaskSupport(nn.Module):
    """Which evidence source was supervised for which task: fundus, OCT, and both together.

    A branch that never saw a label for a task holds no evidence about it, so its
    evidence is set to zero. Two branches trained on disjoint, unpaired datasets can
    then be fused without the untrained combinations adding noise.
    """

    def __init__(self, tasks: tuple[str, ...]) -> None:
        super().__init__()
        self.tasks = tasks
        self.register_buffer("mask", torch.ones(len(tasks), 3))
        self._modalities: list[tuple[float, ...]] | None = None

    def set(self, support: dict[str, tuple[bool, bool, bool]]) -> None:
        for i, task in enumerate(self.tasks):
            self.mask[i] = torch.tensor([float(flag) for flag in support[task]])
        self._modalities = None

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        self._modalities = None

    def modalities(self, task: str) -> tuple[float, ...]:
        """Flags of fundus and OCT for a task as Python values. They are read from the GPU once and not in every step."""
        if self._modalities is None:
            self._modalities = [tuple(row) for row in self.mask[:, :2].tolist()]
        return self._modalities[self.tasks.index(task)]

    def forward(self, task: str, available: torch.Tensor) -> torch.Tensor:
        """Availability (B, 2) restricted to the modalities that know the task."""
        return available * self.mask[self.tasks.index(task), :2]

    def joint(self, task: str) -> torch.Tensor:
        """1 if the task was supervised on eyes with both images, otherwise 0."""
        return self.mask[self.tasks.index(task), 2]


class QualityHead(nn.Module):
    """Predicts image quality per modality from detached features.

    None of the public sets labels OCT quality, so the target is the known severity of
    the synthetic degradation applied during training (see training/transforms.py).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1)) for _ in range(2)
        )

    def forward(self, pooled: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        logits = [head(x.detach().float()).squeeze(-1) for head, x in zip(self.heads, pooled)]
        return torch.sigmoid(torch.stack(logits, -1).float())


class RetinaHMF(nn.Module):
    """Encoders -> shared/private split -> task queries -> evidence fusion per task."""

    evidential = True

    def __init__(self, encoder: DualEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__()
        self.encoder = encoder
        self.support = TaskSupport(tasks)
        self.split = SharedPrivateSplit(encoder.dim, cfg["dropout"]) if cfg["split"] else None
        self.quality = QualityHead(encoder.dim)
        self.fusion = EvidenceFusion(tasks, encoder.dim, cfg)

    def encode(self, batch: dict) -> Tokens:
        return self.encoder(batch["fundus"], batch["oct"], batch["available"], batch["slice_mask"])

    def decode(self, tokens: Tokens, return_attention: bool = False) -> ModelOutput:
        z = (tokens.fundus, tokens.oct)
        pooled = tuple(tokens.pooled(z[m], m) for m in range(2))
        quality = self.quality(pooled)

        embeddings = {"z_f": pooled[0], "z_o": pooled[1]}
        if self.split is not None:
            shared, private = zip(*(self.split(z[m], m) for m in range(2)))
            for m, tag in enumerate("fo"):
                s, p = tokens.pooled(shared[m], m), tokens.pooled(private[m], m)
                embeddings |= {f"s_{tag}": s, f"p_{tag}": p, f"r_{tag}": self.split.rebuild(s, p, m)}
        else:
            shared, private = None, z

        tasks, attention = self.fusion(
            private, shared, tokens.oct_bias, quality, tokens.available, self.support, return_attention
        )
        return ModelOutput(tasks, quality, embeddings, attention)

    def forward(self, batch: dict, return_attention: bool = False) -> ModelOutput:
        return self.decode(self.encode(batch), return_attention)
