"""Post-hoc calibration fitted on validation data only.

For a Dirichlet output the evidence is divided by tau (alpha = 1 + e / tau); for a
softmax output the probabilities are raised to 1 / tau. Both act on the fine classes,
the likelihood is taken in the reporting view (for example DME against no DME).

A model that is right about every one of the few validation eyes would get tau = 0, and
a softmax output would then become 0 or 1 everywhere, a Dirichlet output would not. A weak
log-normal prior on tau (median 1) prevents that and treats both kinds of output alike.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

from losses.label_space import Partition, aggregate

from .metrics import negative_log_likelihood

PRIOR_SD = 0.5  # of log tau: one standard deviation is a factor of 1.65


def rescale(pred: dict[str, np.ndarray], task: str, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated fine-class probabilities and uncertainty of one task."""
    if f"{task}_alpha" in pred:
        alpha = 1.0 + (pred[f"{task}_alpha"].astype(np.float64) - 1.0) / tau
        total = alpha.sum(1, keepdims=True)
        return alpha / total, alpha.shape[1] / total[:, 0]
    log_p = np.log(np.clip(pred[f"{task}_prob"].astype(np.float64), 1e-7, 1.0)) / tau
    p = np.exp(log_p - log_p.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    entropy = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(1) / np.log(p.shape[1])
    return p, entropy


def fit_temperature(pred: dict[str, np.ndarray], task: str, y: np.ndarray, view: Partition) -> float:
    """Most probable tau given the prior and the validation rows whose label resolves the view."""
    known = y >= 0
    n = int(known.sum())
    if n < 10 or len(np.unique(y[known])) < 2:
        return 1.0
    subset = {k: v[known] for k, v in pred.items() if k in (f"{task}_alpha", f"{task}_prob")}

    def objective(log_tau: float) -> float:
        prob, _ = rescale(subset, task, float(np.exp(log_tau)))
        return negative_log_likelihood(aggregate(prob, view), y[known]) + (log_tau / PRIOR_SD) ** 2 / (2 * n)

    return float(np.exp(minimize_scalar(objective, bounds=(-4.0, 4.0), method="bounded").x))
