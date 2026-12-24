"""Multi-task training: how the gradients of DR grading and DME detection are combined."""
from __future__ import annotations

import torch
from torch import nn


def project_conflicts(grads: list[torch.Tensor]) -> tuple[list[torch.Tensor], bool]:
    """PCGrad: remove from each gradient the component that opposes another task."""
    projected, conflict = [], False
    for i, g in enumerate(grads):
        out = g.clone()
        for j, other in enumerate(grads):
            if i == j:
                continue
            dot = (out * other).sum()
            if dot < 0:
                conflict = True
                out = out - dot / other.pow(2).sum().clamp_min(1e-12) * other
        projected.append(out)
    return projected, conflict


class TaskBalancer(nn.Module):
    """Combines task losses with one of: equal, uncertainty, gradnorm, pcgrad.

    "gradnorm" uses the balance point of GradNorm in closed form: the gradient norm of
    task t is set to mean(norms) * r_t ** alpha, where r_t is its relative inverse
    training rate, instead of learning the task weights with a second optimiser.
    """

    METHODS = ("equal", "uncertainty", "gradnorm", "pcgrad")
    LOG_VAR_LR = 0.02  # with the learning rate of the network, the task weights could not move within 800 steps

    def __init__(self, tasks: tuple[str, ...], method: str = "equal", alpha: float = 0.5, momentum: float = 0.95) -> None:
        super().__init__()
        if method not in self.METHODS:
            raise ValueError(f"unknown balancing method: {method}")
        self.tasks = tasks
        self.method = method
        self.alpha = alpha
        self.momentum = momentum
        # Homoscedastic log-variances (Kendall et al.); only used by "uncertainty".
        self.log_var = nn.Parameter(torch.zeros(len(tasks)), requires_grad=method == "uncertainty")
        for name in ("norms", "initial", "current"):
            self.register_buffer(name, torch.zeros(len(tasks)))
        self.conflicts = 0
        self.steps = 0

    @property
    def separates_tasks(self) -> bool:
        """True if the method needs the gradient of each task on its own."""
        return self.method in ("gradnorm", "pcgrad") and len(self.tasks) > 1

    def total(self, task_losses: dict[str, torch.Tensor]) -> torch.Tensor:
        """Scalar objective of the methods that only weight the losses."""
        losses = torch.stack([task_losses[name] for name in self.tasks])
        if self.method == "uncertainty":
            losses = torch.exp(-self.log_var) * losses + 0.5 * self.log_var
        return losses.sum()

    def backward(self, task_losses: dict[str, torch.Tensor], other_loss: torch.Tensor, params: list[nn.Parameter]) -> None:
        """Accumulate .grad of ``params`` from the balanced task losses and the unchanged ``other_loss``."""
        losses = [task_losses[name] for name in self.tasks]
        grads = [
            list(torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)) if loss.requires_grad else [None] * len(params)
            for loss in (*losses, other_loss)
        ]
        self._balance(grads[:-1], torch.stack([x.detach().float() for x in losses]))
        for p, *parts in zip(params, *grads):
            for g in parts:
                if g is not None:
                    p.grad = torch.zeros_like(p) if p.grad is None else p.grad  # has the memory layout that the optimizer expects
                    p.grad += g

    def _balance(self, grads: list[list[torch.Tensor | None]], losses: torch.Tensor) -> None:
        """Change the task gradients in place; the shared parameters are those that every task reaches."""
        shared = [k for k, parts in enumerate(zip(*grads)) if all(g is not None for g in parts)]
        if not shared:
            return
        self.steps += 1
        flat = [torch.cat([task[k].float().flatten() for k in shared]) for task in grads]
        if self.method == "pcgrad":
            flat, conflict = project_conflicts(flat)
            self.conflicts += int(conflict)
            sizes = [grads[0][k].numel() for k in shared]
            for task, vector in zip(grads, flat):
                for k, part in zip(shared, vector.split(sizes)):
                    task[k] = part.view_as(task[k])
        elif self.method == "gradnorm":  # norms on the shared parameters, weights for the whole task loss
            norms = torch.stack([g.norm() for g in flat])
            if self.steps == 1:
                self.norms, self.initial, self.current = norms, losses.clamp_min(1e-6), losses
            keep = self.momentum
            self.norms = keep * self.norms + (1 - keep) * norms
            self.current = keep * self.current + (1 - keep) * losses
            progress = self.current / self.initial
            rate = progress / progress.mean().clamp_min(1e-6)
            scale = self.norms.mean() * rate.pow(self.alpha) / self.norms.clamp_min(1e-12)
            for task, s in zip(grads, scale.clamp(0.1, 10.0)):
                task[:] = [None if g is None else s * g for g in task]
