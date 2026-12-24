"""Modality-specific image encoders built on timm backbones."""
from __future__ import annotations

from pathlib import Path

import timm
import torch
from torch import nn


class ImageEncoder(nn.Module):
    """Wraps any timm backbone and returns a token grid (B, N, C)."""

    def __init__(
        self,
        name: str,
        image_size: int,
        pretrained: bool = True,
        drop_path: float = 0.1,
        in_chans: int = 3,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        kwargs = dict(pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, in_chans=in_chans)
        # Window and patch transformers fix the token grid at build time; ConvNets do not take img_size.
        try:
            self.backbone = timm.create_model(name, img_size=image_size, **kwargs)
        except TypeError:
            self.backbone = timm.create_model(name, **kwargs)
        if hasattr(self.backbone, "head"):
            self.backbone.head = nn.Identity()  # forward_features never uses it
        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
        self.dim = self.backbone.num_features
        self.prefix_tokens = getattr(self.backbone, "num_prefix_tokens", 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Depthwise convolutions run about five times faster in this layout.
        h = self.backbone.forward_features(x.contiguous(memory_format=torch.channels_last))
        if h.ndim == 4:
            channels_first = h.shape[1] == self.dim and h.shape[-1] != self.dim
            return h.flatten(2).transpose(1, 2) if channels_first else h.flatten(1, 2)
        return h[:, self.prefix_tokens :]

    def token_count(self, x: torch.Tensor) -> int:
        reduction = self.backbone.feature_info[-1]["reduction"]
        return (x.shape[-1] // reduction) * (x.shape[-2] // reduction)

    def load_backbone(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.backbone.load_state_dict(state["backbone"])


class PrecomputedTokens(nn.Module):
    """Stands in for a frozen encoder whose token grids were cached on disk."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens.float()

    def token_count(self, tokens: torch.Tensor) -> int:
        return tokens.shape[-2]


class SliceAttention(nn.Module):
    """Gated attention over the B-scans of one eye (attention-based MIL).

    The weights are returned as log-probabilities and later added to the token-level
    attention logits, so informative slices dominate without averaging tokens that
    are not spatially aligned across slices.
    """

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.value = nn.Linear(dim, hidden)
        self.gate = nn.Linear(dim, hidden)
        self.score = nn.Linear(hidden, 1)

    def forward(self, slices: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """slices (B,S,D), mask (B,S) -> log weights (B,S), -inf on absent slices."""
        logits = self.score(torch.tanh(self.value(slices)) * torch.sigmoid(self.gate(slices))).squeeze(-1)
        logits = logits.float()
        # Rows without any slice belong to eyes without OCT; keep them finite, they are masked later.
        safe = mask | ~mask.any(1, keepdim=True)
        return torch.log_softmax(logits.masked_fill(~safe, float("-inf")), dim=-1)
