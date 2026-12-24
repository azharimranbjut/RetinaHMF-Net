"""Shared-private factorisation of the modality tokens (contribution 2, PSPL)."""
from __future__ import annotations

import torch
from torch import nn


class SharedPrivateSplit(nn.Module):
    """Splits each modality's tokens into a cross-modal and a modality-only stream."""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()

        def branch() -> nn.Sequential:
            return nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))

        self.shared = nn.ModuleList(branch() for _ in range(2))
        self.private = nn.ModuleList(branch() for _ in range(2))
        self.decoder = nn.ModuleList(nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim)) for _ in range(2))

    def forward(self, tokens: torch.Tensor, modality: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.shared[modality](tokens), self.private[modality](tokens)

    def rebuild(self, shared: torch.Tensor, private: torch.Tensor, modality: int) -> torch.Tensor:
        return self.decoder[modality](torch.cat([shared, private], dim=-1))
