"""Conventional fusion baselines that share the encoders and heads of RetinaHMF-Net.

``fusion`` is one of
    early         channel stacking into a single encoder (use EarlyFusionEncoder)
    concat        concatenation of pooled features
    gated         gated multimodal unit
    bilinear      low-rank bilinear pooling
    cross_attention   bidirectional cross-attention between token grids
    transformer   joint transformer over all tokens
    average       decision level: mean of the two probability vectors
    product       decision level: product of experts (ProbEn), assumes independent modalities
    dempster      decision level: trusted multi-view fusion with Dempster's rule
Feature-level models replace a missing modality by a learned embedding, which is
stronger than zeros. In all models a modality that never had a label for a task counts as
missing for this task, so that training without paired eyes is possible with each of them.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from losses.label_space import SPACES

from .backbone import DualEncoder, Tokens
from .encoders import ImageEncoder
from .pathology_disentanglement import SharedPrivateSplit
from .retinahmf import ModelOutput, TaskSupport
from .uncertainty_fusion import FusedTask, Opinion, SoftmaxOpinion, dempster, evidence_head, pool_probabilities, to_evidence

FEATURE_LEVEL = ("early", "concat", "gated", "bilinear", "cross_attention", "transformer")
DECISION_LEVEL = ("average", "product", "dempster")


class EarlyFusionEncoder(nn.Module):
    """One backbone on the channel stack [fundus RGB, first OCT scan]."""

    def __init__(self, backbone: str, image_size: int, dim: int, pretrained: bool, drop_path: float, grad_checkpointing: bool) -> None:
        super().__init__()
        self.encoder = ImageEncoder(backbone, image_size, pretrained, drop_path, in_chans=6, grad_checkpointing=grad_checkpointing)
        self.proj = nn.Sequential(nn.LayerNorm(self.encoder.dim), nn.Linear(self.encoder.dim, dim))
        self.dim = dim

    def forward(self, fundus, oct_scans, available, slice_mask) -> Tokens:
        first = oct_scans[:, 0] * slice_mask[:, 0].float()[:, None, None, None]
        first = F.interpolate(first, size=fundus.shape[-2:], mode="bilinear", align_corners=False)
        on = available.float()[:, :, None, None, None]
        z = self.proj(self.encoder(torch.cat([fundus * on[:, 0], first * on[:, 1]], dim=1)))
        empty = z.new_zeros(z.shape[0], 1, self.dim)
        seen = torch.ones_like(available)
        seen[:, 1] = 0
        return Tokens(z, empty, z.new_zeros(z.shape[0], 1), seen)


class FeatureFusion(nn.Module):
    """Maps both token streams to a single joint vector used by every task."""

    def __init__(self, kind: str, dim: int, heads: int, dropout: float, rank: int = 8) -> None:
        super().__init__()
        self.kind = kind
        self.missing = nn.Parameter(torch.zeros(2, dim))
        if kind in ("concat", "cross_attention"):
            self.mlp = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, dim), nn.GELU(), nn.Dropout(dropout))
        if kind == "cross_attention":
            self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(2))
            self.cross = nn.ModuleList(nn.MultiheadAttention(dim, heads, dropout, batch_first=True) for _ in range(2))
        if kind == "gated":
            self.value = nn.ModuleList(nn.Linear(dim, dim) for _ in range(2))
            self.gate = nn.Linear(2 * dim, dim)
        if kind == "bilinear":
            self.factor = nn.ModuleList(nn.Linear(dim, dim * rank) for _ in range(2))
            self.rank = rank
            self.norm_out = nn.LayerNorm(dim)
        if kind == "transformer":
            self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
            self.modality = nn.Parameter(torch.randn(2, dim) * 0.02)
            layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, "gelu", batch_first=True, norm_first=True)
            self.blocks = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.norm_out = nn.LayerNorm(dim)

    def forward(self, tokens: Tokens, stream: tuple[torch.Tensor, torch.Tensor], available: torch.Tensor) -> torch.Tensor:
        on = available.to(stream[0].dtype)
        z = [stream[m] * on[:, m, None, None] + self.missing[m] * (1 - on[:, m, None, None]) for m in range(2)]
        x = [tokens.pooled(stream[m], m) * on[:, m, None] + self.missing[m] * (1 - on[:, m, None]) for m in range(2)]
        if self.kind == "early":
            return x[0]
        if self.kind == "concat":
            return self.mlp(torch.cat(x, -1))
        if self.kind == "gated":
            g = torch.sigmoid(self.gate(torch.cat(x, -1)))
            return g * torch.tanh(self.value[0](x[0])) + (1 - g) * torch.tanh(self.value[1](x[1]))
        if self.kind == "bilinear":
            f, o = (self.factor[m](x[m]).view(x[m].shape[0], self.rank, -1) for m in range(2))
            return self.norm_out((f * o).sum(1))

        hidden_oct = torch.isinf(tokens.oct_bias) & (on[:, 1] > 0)[:, None]
        if self.kind == "cross_attention":
            f, o = self.norm[0](z[0]), self.norm[1](z[1])
            f2 = z[0] + self.cross[0](f, o, o, key_padding_mask=hidden_oct, need_weights=False)[0]
            o2 = z[1] + self.cross[1](o, f, f, need_weights=False)[0]
            return self.mlp(torch.cat([f2.mean(1), tokens.pooled(o2, 1)], -1))
        if self.kind == "transformer":
            b = z[0].shape[0]
            sequence = torch.cat([self.cls.expand(b, -1, -1), z[0] + self.modality[0], z[1] + self.modality[1]], 1)
            # A missing modality is one placeholder token, whatever the number of B-scans in the rest of the batch.
            spare = [(on[:, m] == 0)[:, None] & (torch.arange(z[m].shape[1], device=on.device) > 0) for m in range(2)]
            pad = torch.cat([hidden_oct.new_zeros(b, 1), spare[0], hidden_oct | spare[1]], 1)
            return self.norm_out(self.blocks(sequence, src_key_padding_mask=pad)[:, 0])
        raise ValueError(f"unknown fusion: {self.kind}")


class BaselineModel(nn.Module):
    def __init__(self, encoder: DualEncoder | EarlyFusionEncoder, tasks: tuple[str, ...], cfg: dict) -> None:
        super().__init__()
        self.encoder = encoder
        self.support = TaskSupport(tasks)
        self.single_answers = True  # also answer from each image alone; only the training on pairs needs it
        self.kind = cfg["fusion"]
        if self.kind not in FEATURE_LEVEL + DECISION_LEVEL:
            raise ValueError(f"unknown fusion: {self.kind}")
        self.evidential = bool(cfg["evidential"]) or self.kind == "dempster"
        self.activation = cfg["evidence"]
        dim, dropout, heads = encoder.dim, cfg["dropout"], cfg["heads"]
        self.split = SharedPrivateSplit(dim, dropout) if cfg["split"] else None
        if self.split is not None:
            self.merge = nn.ModuleList(nn.Linear(2 * dim, dim) for _ in range(2))
        if self.kind in DECISION_LEVEL:
            self.heads = nn.ModuleDict(
                {t: nn.ModuleList(evidence_head(dim, SPACES[t].num_classes, dropout) for _ in range(2)) for t in tasks}
            )
        else:
            self.joint = FeatureFusion(self.kind, dim, heads, dropout)
            self.heads = nn.ModuleDict({t: evidence_head(dim, SPACES[t].num_classes, dropout) for t in tasks})

    def encode(self, batch: dict) -> Tokens:
        return self.encoder(batch["fundus"], batch["oct"], batch["available"], batch["slice_mask"])

    def decode(self, tokens: Tokens, return_attention: bool = False) -> ModelOutput:
        stream, embeddings = [tokens.fundus, tokens.oct], {}
        for m, tag in enumerate("fo"):
            embeddings[f"z_{tag}"] = tokens.pooled(stream[m], m)
            if self.split is not None:
                shared, private = self.split(stream[m], m)
                s, p = tokens.pooled(shared, m), tokens.pooled(private, m)
                embeddings |= {f"s_{tag}": s, f"p_{tag}": p, f"r_{tag}": self.split.rebuild(s, p, m)}
                stream[m] = self.merge[m](torch.cat([shared, private], -1))

        both = tokens.available.float()
        masks = [both, *(both * alone for alone in torch.eye(2, device=both.device))]
        predict = self._decision_level if self.kind in DECISION_LEVEL else self._feature_level
        per_mask = [predict(tokens, stream, mask) for mask in masks[: 3 if self.single_answers else 1]]
        per_mask += [dict.fromkeys(self.heads)] * (3 - len(per_mask))
        tasks = {
            t: FusedTask(per_mask[0][t], per_mask[1][t], per_mask[2][t], both, both.new_zeros(len(both)), both.new_zeros(len(both), 4))
            for t in self.heads
        }
        return ModelOutput(tasks, None, embeddings, {})

    def forward(self, batch: dict, return_attention: bool = False) -> ModelOutput:
        return self.decode(self.encode(batch), return_attention)

    def _opinion(self, logits: torch.Tensor):
        return Opinion(1.0 + to_evidence(logits, self.activation)) if self.evidential else SoftmaxOpinion(logits.float().softmax(-1))

    def _feature_level(self, tokens: Tokens, stream, mask: torch.Tensor) -> dict:
        out, joint = {}, {}  # the tasks share one vector unless they know different modalities
        for t, head in self.heads.items():
            known = self.support.modalities(t)
            if known not in joint:
                joint[known] = self.joint(tokens, tuple(stream), self.support(t, mask))
            out[t] = self._opinion(head(joint[known]))
        return out

    def _decision_level(self, tokens: Tokens, stream, mask: torch.Tensor) -> dict:
        pooled = [tokens.pooled(stream[m], m) for m in range(2)]
        out = {}
        for t, heads in self.heads.items():
            opinions = [self._opinion(heads[m](pooled[m])) for m in range(2)]
            usable = self.support(t, mask)
            if self.kind == "dempster":
                out[t] = dempster(*opinions, usable)
            else:
                out[t] = SoftmaxOpinion(pool_probabilities([op.prob for op in opinions], usable, self.kind))
        return out
