"""Two modality-specific encoders projected into a common token space."""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import torch
from torch import nn

from .encoders import PrecomputedTokens, SliceAttention


def grid_positions(count: int, dim: int, device: torch.device) -> torch.Tensor:
    """Fixed 2-D sine-cosine code of a square token grid, shape (count, dim).

    Macular edema depends on where a lesion lies relative to the fovea, which
    attention over an unordered token set could not see.
    """
    side = math.isqrt(count)
    if side * side != count or dim % 4:
        raise ValueError(f"need a square grid and a dimension divisible by 4, got {count} tokens and dim {dim}")
    axis = torch.arange(side, device=device, dtype=torch.float32)
    rate = 100.0 ** (-torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4))
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    angles = [grid.flatten()[:, None] * rate for grid in (y, x)]
    return torch.cat([f(a) for a in angles for f in (torch.sin, torch.cos)], dim=1)


@dataclass
class Tokens:
    fundus: torch.Tensor      # (B, Nf, D), zeros where fundus is missing
    oct: torch.Tensor         # (B, S*No, D), zeros where OCT is missing
    oct_bias: torch.Tensor    # (B, S*No) log slice weights, -inf on absent slices
    available: torch.Tensor   # (B, 2) availability of fundus and OCT

    @cached_property
    def oct_weight(self) -> torch.Tensor:
        return torch.softmax(self.oct_bias.float(), dim=-1)

    def pooled(self, stream: torch.Tensor, modality: int) -> torch.Tensor:
        """Mean over tokens; OCT tokens are weighted by their slice attention."""
        if modality == 0:
            return stream.mean(1)
        return torch.einsum("bn,bnd->bd", self.oct_weight.to(stream.dtype), stream)


class DualEncoder(nn.Module):
    """``fundus_encoder`` and ``oct_encoder`` map their input to tokens (B, N, C).

    They are ImageEncoder for end-to-end training or PrecomputedTokens when the
    stage-1 encoders are frozen and their outputs were cached.
    """

    def __init__(self, fundus_encoder: nn.Module, oct_encoder: nn.Module, dim: int) -> None:
        super().__init__()
        self.fundus_encoder = fundus_encoder
        self.oct_encoder = oct_encoder
        self.fundus_proj = nn.Sequential(nn.LayerNorm(fundus_encoder.dim), nn.Linear(fundus_encoder.dim, dim))
        self.oct_proj = nn.Sequential(nn.LayerNorm(oct_encoder.dim), nn.Linear(oct_encoder.dim, dim))
        self.slice_attention = SliceAttention(dim)
        self.dim = dim

    def forward(
        self, fundus: torch.Tensor, oct_scans: torch.Tensor, available: torch.Tensor, slice_mask: torch.Tensor
    ) -> Tokens:
        """fundus (B, ...); oct_scans (B, S, ...); available (B, 2); slice_mask (B, S)."""
        has_fundus = available[:, 0] > 0
        slice_mask = slice_mask.bool() & (available[:, 1] > 0)[:, None]
        z_f = self._encode(self.fundus_encoder, self.fundus_proj, fundus, has_fundus)
        z_o = self._encode(self.oct_encoder, self.oct_proj, oct_scans.flatten(0, 1), slice_mask.flatten())
        b, s = slice_mask.shape
        n = z_o.shape[1]
        z_o = z_o.view(b, s, n, self.dim)
        log_weight = self.slice_attention(z_o.mean(2), slice_mask)
        bias = log_weight[:, :, None].expand(b, s, n).reshape(b, s * n)
        return Tokens(z_f, z_o.reshape(b, s * n, self.dim), bias, available)

    def _encode(self, encoder: nn.Module, proj: nn.Module, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Run the encoder on present images only and leave zeros elsewhere."""
        if isinstance(encoder, PrecomputedTokens):  # nothing expensive to skip
            z = proj(encoder(x))
            return (z + grid_positions(z.shape[1], self.dim, z.device).to(z.dtype)) * keep[:, None, None]
        if not keep.any():
            return x.new_zeros(x.shape[0], encoder.token_count(x), self.dim, dtype=torch.float32)
        z = proj(encoder(x[keep]))
        z = z + grid_positions(z.shape[1], self.dim, z.device).to(z.dtype)
        out = z.new_zeros(x.shape[0], z.shape[1], z.shape[2])
        out[keep] = z
        return out
