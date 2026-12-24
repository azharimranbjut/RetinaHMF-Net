"""Shared-private representation losses (contribution 2, PSPL)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .evidential_loss import masked_mean


def masked_info_nce(
    shared_f: torch.Tensor,
    shared_o: torch.Tensor,
    patient: torch.Tensor,
    label_key: torch.Tensor | None = None,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric InfoNCE over genuine same-eye pairs with false negatives removed.

    ``patient`` holds an integer per pair; other pairs of the same patient are never
    negatives. ``label_key`` optionally holds an integer code of the joint diagnosis;
    pairs with the same non-negative code are clinically similar and are removed from
    the negatives as well.
    """
    n = shared_f.shape[0]
    if n < 2:
        return (shared_f.sum() + shared_o.sum()) * 0.0
    f = F.normalize(shared_f.float(), dim=-1)
    o = F.normalize(shared_o.float(), dim=-1)
    logits = f @ o.t() / temperature

    similar = patient[:, None] == patient[None, :]
    if label_key is not None:
        similar = similar | ((label_key[:, None] == label_key[None, :]) & (label_key[:, None] >= 0))
    logits = logits.masked_fill(similar & ~torch.eye(n, dtype=torch.bool, device=logits.device), float("-inf"))
    target = torch.arange(n, device=logits.device)
    both_ways = F.cross_entropy(logits, target, reduction="none") + F.cross_entropy(logits.t(), target, reduction="none")
    # A pair whose negatives were all removed carries no contrast and is skipped. "similar" is symmetric,
    # so this concerns the same pairs in both directions.
    return 0.5 * masked_mean(both_ways, (~similar).any(1))


def cross_correlation_penalty(shared: torch.Tensor, private: torch.Tensor) -> torch.Tensor:
    """Mean squared correlation between every shared and every private dimension.

    Standardising over the batch stops the network from minimising the penalty by
    shrinking either representation.
    """
    n = shared.shape[0]
    if n < 2:
        return (shared.sum() + private.sum()) * 0.0
    s = _standardise(shared.float())
    p = _standardise(private.float())
    corr = s.t() @ p / n
    return corr.pow(2).mean()


def _standardise(x: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(0, keepdim=True)
    return x / (x.pow(2).mean(0, keepdim=True) + 1e-4).sqrt()


def reconstruction_loss(target: torch.Tensor, rebuilt: torch.Tensor) -> torch.Tensor:
    """Scale-free reconstruction of the pre-split embedding from both parts."""
    target = F.layer_norm(target.float().detach(), target.shape[-1:])
    return F.mse_loss(rebuilt.float(), target)
