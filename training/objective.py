"""Complete training objective

    L = sum_t L_t  +  L_PSPL  +  L_quality  +  L_KD

The published models of models/published.py add their own terms to the first one instead of the others.

L_t scores the answer from all available images. A paired eye also trains the answers from
each of its two images alone (MMRD); the three answers share the weight of its label, so a
labelled eye counts the same in every method, with one image or two. All label handling goes
through the partition loss, so samples from any dataset can share a batch.

The reliability has no loss of its own. It minimises sum_t L_t as well, but on other patients and
after the rest of the network is finished (engine.fit_reliability).
"""
from __future__ import annotations

from functools import lru_cache

import torch

from losses.contrastive_loss import cross_correlation_penalty, masked_info_nce, reconstruction_loss
from losses.distillation_loss import belief_distillation
from losses.evidential_loss import (
    masked_mean, misleading_evidence_kl, partition_nll_dirichlet, partition_nll_softmax, set_nll_dirichlet, set_nll_softmax,
)
from losses.label_space import SPACES, LabelSpace
from models.retinahmf import ModelOutput


@lru_cache(maxsize=64)
def _rows(flags: tuple[bool, ...], device: torch.device) -> torch.Tensor:
    """Numbers of the flagged rows, kept on the device because a new copy in every step would wait for the GPU."""
    return torch.tensor([i for i, flag in enumerate(flags) if flag], dtype=torch.long, device=device)


class Objective:
    def __init__(self, cfg: dict, tasks: tuple[str, ...]) -> None:
        self.w = cfg["loss"]
        self.tasks = tasks
        self.subset_training = cfg["train"]["subset_training"]
        if self.w["kd_weighting"] not in ("none", "confidence"):
            raise ValueError(f"unknown loss.kd_weighting: {self.w['kd_weighting']}")
        self.family = cfg["train"]["partitions"]
        self.spaces = {name: SPACES[name] for name in tasks}
        if self.family == "finest":
            self.spaces = {k: LabelSpace(s.name, s.classes, s.partitions[:1], s.decision, s.ordinal) for k, s in self.spaces.items()}
        elif self.family == "decision":
            self.spaces = {k: LabelSpace(s.name, s.classes, (s.decision,), s.decision, s.ordinal) for k, s in self.spaces.items()}
        elif self.family not in ("scheme", "label", "set"):
            raise ValueError(f"unknown train.partitions: {self.family}")

    def __call__(self, out: ModelOutput, batch: dict, progress: float | torch.Tensor) -> tuple[dict, torch.Tensor, dict]:
        """Loss per task, the sum of all other terms, and detached values for the log.

        `progress` runs from 0 to 1 over the training. A recorded step needs it as a tensor.
        """
        available = batch["available"] > 0
        task_losses, parts = self.label_losses(out, batch, progress), self._representation(out, batch)
        if out.quality is not None and self.w["quality"] > 0:
            parts["quality"] = self.w["quality"] * masked_mean((out.quality - batch["quality"]).pow(2), available)
        if self.subset_training and self.w["kd"] > 0:
            parts["kd"] = self.w["kd"] * sum(self._distil(out.tasks[t], available.all(1)) for t in self.tasks)
        parts |= getattr(out, "losses", {})
        other = sum(parts.values()) if parts else batch["available"].sum() * 0.0
        return task_losses, other, {k: v.detach() for k, v in (task_losses | parts).items()}

    def label_losses(self, out: ModelOutput, batch: dict, progress: float | torch.Tensor) -> dict[str, torch.Tensor]:
        """L_t of every task: the answer from all images and, for a pair, those from each image alone."""
        kl = self.w["kl"] * torch.as_tensor(progress / max(self.w["kl_warmup"], 1e-6)).clamp(max=1.0)
        available = batch["available"] > 0
        paired, losses = available.all(1), {}
        for name in self.tasks:
            fused = out.tasks[name]
            scheme = batch[f"{name}_scheme"] if self.family == "scheme" else None
            answers = [fused.full, fused.fundus, fused.oct] if self.subset_training else [fused.full]
            loss, labelled = self._label_loss(answers, batch[name], self.spaces[name], scheme, kl)
            per_eye = loss[0]
            if self.subset_training:
                s = self.w["subset"]
                per_eye = torch.where(paired, (loss[0] + s * (loss[1] + loss[2])) / (1 + 2 * s), per_eye)
            losses[name] = masked_mean(per_eye, batch["weight"] * (labelled & available.any(1)))
        return losses

    def _label_loss(
        self, answers: list, y: torch.Tensor, space: LabelSpace, scheme: torch.Tensor | None, kl: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Loss of every answer and row (answers, B), and the rows whose label says something (B,)."""
        n, y_all = len(answers), y.repeat(len(answers), 1)
        scored = None if scheme is None else scheme.repeat(n, 1)
        if hasattr(answers[0], "alpha"):
            alpha = torch.cat([op.alpha for op in answers])
            nll, on = set_nll_dirichlet(alpha, y_all) if self.family == "set" else partition_nll_dirichlet(alpha, y_all, space, scored)
            nll = nll + kl * misleading_evidence_kl(alpha, y_all)
        else:
            prob = torch.cat([op.prob for op in answers])
            nll, on = set_nll_softmax(prob, y_all) if self.family == "set" else partition_nll_softmax(prob, y_all, space, scored)
        return nll.view(n, -1), on.view(n, -1)[0]

    def _representation(self, out: ModelOutput, batch: dict) -> dict:
        e, shown = out.embeddings, batch["shown"]
        if "s_f" not in e:
            return {}
        choose = lambda flags: _rows(tuple(flags.tolist()), e["s_f"].device)
        parts, paired = {}, choose(shown.all(1))
        if self.w["align"] > 0 and len(paired) > 1:
            parts["align"] = self.w["align"] * masked_info_nce(
                e["s_f"][paired], e["s_o"][paired], batch["patient"][paired], batch["label_key"][paired], self.w["temperature"]
            )
        for m, tag in enumerate("fo"):
            rows = choose(shown[:, m])
            if len(rows):
                parts[f"orth_{tag}"] = self.w["orth"] * cross_correlation_penalty(e[f"s_{tag}"][rows], e[f"p_{tag}"][rows])
                parts[f"rec_{tag}"] = self.w["recon"] * reconstruction_loss(e[f"z_{tag}"][rows], e[f"r_{tag}"][rows])
        return parts

    def _distil(self, fused, paired: torch.Tensor) -> torch.Tensor:
        weight = fused.full.uncertainty if self.w["kd_weighting"] == "confidence" else None
        return sum(belief_distillation(fused.full.prob, op.prob, paired, weight) for op in (fused.fundus, fused.oct))
