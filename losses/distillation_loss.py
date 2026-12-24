"""Marginalisation-consistent distillation (contribution 4, MMRD).

If modality o is missing, the correct prediction from f alone is the average of the
full prediction over what o could have shown:

    p(y | x_f) = E[ p(y | x_f, x_o) | x_f ].

The student that minimises E[ w * KL(teacher || student) | x_f ] is
E[w * p_T | x_f] / E[w | x_f]. The two agree if and only if, for every class, w and the
teacher probability are uncorrelated given x_f. Weighting by the confidence of the
multimodal teacher usually breaks that, because cases in which the missing image was
decisive count more. The default is therefore an unweighted forward KL at temperature 1
(Collier et al., 2022); "confidence" weighting is kept only for the ablation. The weighted
optimum is known as well (Dai et al., 2026), so this is a design choice, not a new method.

Only class probabilities are distilled. The amount of evidence is learned from labels,
so a single-modality branch stays free to be less certain than the full model.
"""
from __future__ import annotations

import torch


def belief_distillation(
    teacher_prob: torch.Tensor,
    student_prob: torch.Tensor,
    mask: torch.Tensor,
    teacher_uncertainty: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward KL(teacher || student) averaged over the rows selected by ``mask``.

    Passing ``teacher_uncertainty`` switches on the biased confidence weighting.
    """
    teacher = teacher_prob.detach().float().clamp_min(1e-7)
    student = student_prob.float().clamp_min(1e-7)
    kl = (teacher * (teacher.log() - student.log())).sum(-1)
    weight = mask.float()
    if teacher_uncertainty is not None:
        weight = weight * (1.0 - teacher_uncertainty.detach().float()).clamp(0.0, 1.0)
    return (kl * weight).sum() / weight.sum().clamp_min(1e-6)
