"""Partition-consistent evidential loss (contribution 1, HSL).

For p ~ Dir(alpha) and any partition G of the classes, the block probabilities are
again Dirichlet with the block-wise summed concentrations. The Bayes risk of the
cross-entropy for the block that contains the label is therefore closed-form:

    E[-log p_G(y)] = digamma(S) - digamma(sum_{c in G(y)} alpha_c),   S = sum_c alpha_c

This risk of a label set follows Li et al. (HENN, 2024). Applied to the ordinal cuts
{<=k} | {>k} it is an ordinal loss from a single head, compare Cai et al. (EVORA, 2024).
The loss of a sample is the mean over the partitions that its dataset resolves. Every
term is a proper score of the same distribution, and so is their mean.
"""
from __future__ import annotations

import math
from functools import lru_cache

import torch

from .label_space import LabelSpace


@lru_cache(maxsize=32)
def _blocks(space: LabelSpace, device: torch.device) -> torch.Tensor:
    """The partitions as a tensor (P,M,K) that stays on the device."""
    return space.block_tensor.to(device)


def _resolve(
    label_set: torch.Tensor, space: LabelSpace, scheme: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return blocks (P,M,K), the block holding each label (B,P,M) and flags of the scored partitions (B,P)."""
    blocks = _blocks(space, label_set.device)
    inside = torch.einsum("bk,pmk->bpm", label_set.float(), blocks)
    holds_label = inside == label_set.float().sum(-1)[:, None, None]
    # A padded (empty) block would "hold" an empty label set; label sets are never empty.
    holds_label = holds_label & (blocks.sum(-1)[None] > 0)
    resolved = holds_label.any(-1)
    return blocks, holds_label, resolved if scheme is None else resolved & scheme


def _mean_over_resolved(terms: torch.Tensor, resolved: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    count = resolved.sum(-1)
    return (terms * resolved).sum(-1) / count.clamp_min(1), count > 0


def partition_nll_dirichlet(
    alpha: torch.Tensor, label_set: torch.Tensor, space: LabelSpace, scheme: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-sample evidential loss and a flag marking samples that carry any label.

    ``scheme`` (B, P) flags the partitions that the dataset of each sample resolves. Without it
    every sample is scored on all partitions that its own label resolves, which is biased as
    soon as a dataset mixes labels of different resolution (kept for the ablation).
    """
    alpha = alpha.float()
    blocks, holds_label, resolved = _resolve(label_set, space, scheme)
    block_alpha = torch.einsum("bk,pmk->bpm", alpha, blocks)
    label_alpha = (block_alpha * holds_label).sum(-1)
    label_alpha = torch.where(resolved, label_alpha, torch.ones_like(label_alpha))
    terms = torch.digamma(alpha.sum(-1))[:, None] - torch.digamma(label_alpha)
    return _mean_over_resolved(terms, resolved)


def partition_nll_softmax(
    prob: torch.Tensor, label_set: torch.Tensor, space: LabelSpace, scheme: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Same supervision for ordinary softmax probabilities (used by the baselines)."""
    prob = prob.float()
    blocks, holds_label, resolved = _resolve(label_set, space, scheme)
    block_prob = torch.einsum("bk,pmk->bpm", prob, blocks)
    label_prob = (block_prob * holds_label).sum(-1)
    label_prob = torch.where(resolved, label_prob, torch.ones_like(label_prob))
    return _mean_over_resolved(-torch.log(label_prob.clamp_min(1e-7)), resolved)


def set_nll_dirichlet(alpha: torch.Tensor, label_set: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Marginal likelihood of the label set, the usual loss for partial labels (ablation)."""
    alpha, y = alpha.float(), label_set.float()
    return torch.digamma(alpha.sum(-1)) - torch.digamma((alpha * y).sum(-1)), y.amin(-1) == 0


def set_nll_softmax(prob: torch.Tensor, label_set: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = label_set.float()
    return -torch.log((prob.float() * y).sum(-1).clamp(1e-7, 1.0)), y.amin(-1) == 0


def dirichlet_kl_to_uniform(alpha: torch.Tensor) -> torch.Tensor:
    """KL( Dir(alpha) || Dir(1) )."""
    alpha = alpha.float()
    k = alpha.shape[-1]
    s = alpha.sum(-1)
    return (
        torch.lgamma(s)
        - math.lgamma(k)
        - torch.lgamma(alpha).sum(-1)
        + ((alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(s)[..., None])).sum(-1)
    )


def misleading_evidence_kl(alpha: torch.Tensor, label_set: torch.Tensor) -> torch.Tensor:
    """Penalise evidence for classes that the label rules out.

    Classes inside the label set are reset to 1, so a coarse label only penalises
    what it excludes and a missing label gives exactly zero.
    """
    kept = torch.where(label_set > 0, torch.ones_like(alpha), alpha)
    return dirichlet_kl_to_uniform(kept)


def masked_mean(per_sample: torch.Tensor, mask: torch.Tensor, dim: int | None = None) -> torch.Tensor:
    """Mean over the masked samples; an empty mask gives a zero that keeps the graph alive."""
    weights = mask.float()
    return (per_sample * weights).sum(dim) / weights.sum(dim).clamp_min(1e-8)
