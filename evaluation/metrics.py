"""Diagnostic, calibration and selective-prediction metrics.

Every function takes plain NumPy arrays: ``prob`` (N, K) and integer labels ``y`` (N,).
Metrics that are undefined for the given labels return NaN instead of raising, so a
bootstrap replicate that misses a class does not stop the analysis. AUROC and AUPRC equal
those of scikit-learn (tests/test_metrics.py) without its input checks, which would take
most of the time of a bootstrap.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def _sens_spec(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        return tp / (tp + fn), tn / (tn + fp)


def _nanmean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def binary_auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability that a positive case scores higher than a negative one; ties count one half."""
    score, positive = np.asarray(score), np.asarray(positive, dtype=bool)
    pos, neg = score[positive], np.sort(score[~positive])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    below = np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")
    return float(below.sum() / (2 * len(pos) * len(neg)))


def average_precision(score: np.ndarray, positive: np.ndarray) -> float:
    """Precision averaged over the recall steps, one step per distinct score."""
    score, positive = np.asarray(score), np.asarray(positive, dtype=bool)
    if not positive.any():
        return float("nan")
    order = np.argsort(-score, kind="stable")
    last = np.r_[np.flatnonzero(np.diff(score[order])), len(score) - 1]  # tied cases enter together
    hits = np.cumsum(positive[order])[last]
    return float((np.diff(np.r_[0, hits]) * hits / (last + 1)).sum() / hits[-1])


def auroc(prob: np.ndarray, y: np.ndarray) -> float:
    """Binary AUROC, or the macro average of one-vs-rest AUROC over the classes present."""
    if prob.shape[1] == 2:
        return binary_auroc(prob[:, 1], y == 1)
    return _nanmean([binary_auroc(prob[:, c], y == c) for c in range(prob.shape[1])])


def auprc(prob: np.ndarray, y: np.ndarray) -> float:
    if prob.shape[1] == 2:
        return average_precision(prob[:, 1], y == 1) if (y == 0).any() else float("nan")
    return _nanmean([average_precision(prob[:, c], y == c) for c in range(prob.shape[1])])


def quadratic_kappa(pred: np.ndarray, y: np.ndarray, classes: int) -> float:
    """Quadratic weighted kappa; NaN if prediction and label are the same constant."""
    observed = np.bincount(np.asarray(y) * classes + pred, minlength=classes**2).reshape(classes, classes)
    weight = (np.arange(classes)[:, None] - np.arange(classes)) ** 2
    chance = (weight * np.outer(observed.sum(1), observed.sum(0))).sum() / max(len(y), 1)
    return float(1.0 - (weight * observed).sum() / chance) if chance > 0 else float("nan")


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        inside = index == b
        if inside.any():
            ece += inside.mean() * abs(correct[inside].mean() - confidence[inside].mean())
    return float(ece)


def brier_score(prob: np.ndarray, y: np.ndarray) -> float:
    onehot = np.eye(prob.shape[1])[y]
    return float(((prob - onehot) ** 2).sum(1).mean())


def negative_log_likelihood(prob: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(prob[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def risk_coverage(uncertainty: np.ndarray, error: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coverage and selective risk when the most certain cases are kept first."""
    order = np.argsort(uncertainty, kind="stable")
    cumulative = np.cumsum(error[order])
    kept = np.arange(1, len(error) + 1)
    return kept / len(error), cumulative / kept


def selective_metrics(uncertainty: np.ndarray, error: np.ndarray) -> dict[str, float]:
    _, risk = risk_coverage(uncertainty, error)
    _, best = risk_coverage(error.astype(float), error)
    return {
        "aurc": float(risk.mean()),
        "eaurc": float(risk.mean() - best.mean()),
        "error_auroc": binary_auroc(uncertainty, error == 1),
        "risk_at_80": float(risk[max(int(np.ceil(0.8 * len(error))) - 1, 0)]),
    }


def classification_metrics(prob: np.ndarray, y: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    """All diagnostic endpoints. ``threshold`` applies to the positive class of a binary task."""
    k = prob.shape[1]
    if k == 2:
        pred = (prob[:, 1] >= (0.5 if threshold is None else threshold)).astype(int)
    else:
        pred = prob.argmax(1)
    cm = confusion_matrix(y, pred, labels=np.arange(k))
    sens, spec = _sens_spec(cm)
    present = cm.sum(1) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {
            "accuracy": float((pred == y).mean()),
            "balanced_accuracy": _nanmean(sens[present]),
            "macro_f1": float(f1_score(y, pred, labels=np.flatnonzero(present), average="macro", zero_division=0)),
            "sensitivity": float(sens[1]) if k == 2 else _nanmean(sens[present]),
            "specificity": float(spec[1]) if k == 2 else _nanmean(spec[present]),
            "auroc": auroc(prob, y),
            "auprc": auprc(prob, y),
        }
        if k > 2:
            out["qwk"] = quadratic_kappa(pred, y, k)
            out["mae"] = float(np.abs(pred - y).mean())
    confidence = prob.max(1)
    top1 = prob.argmax(1) == y
    out["ece"] = expected_calibration_error(confidence, top1)
    out["brier"] = brier_score(prob, y)
    out["nll"] = negative_log_likelihood(prob, y)
    return out


def full_report(
    prob: np.ndarray, y: np.ndarray, uncertainty: np.ndarray, threshold: float | None = None
) -> dict[str, float]:
    """``aurc`` ranks cases by the model's own uncertainty, ``aurc_confidence`` by 1 - max p.

    The second score exists for every model, so it is the fair one across methods.
    """
    error = (prob.argmax(1) != y).astype(int)
    out = classification_metrics(prob, y, threshold) | selective_metrics(uncertainty, error)
    out |= {f"{k}_confidence": v for k, v in selective_metrics(1.0 - prob.max(1), error).items()}
    return out


def youden_threshold(prob_pos: np.ndarray, y: np.ndarray) -> float:
    """Operating point that maximises sensitivity + specificity (fit on validation data only)."""
    candidates = np.unique(prob_pos)
    if len(np.unique(y)) < 2:
        return 0.5
    pos, neg = np.sort(prob_pos[y == 1]), np.sort(prob_pos[y == 0])
    sens = 1.0 - np.searchsorted(pos, candidates, side="left") / len(pos)
    spec = np.searchsorted(neg, candidates, side="left") / len(neg)
    return float(candidates[np.argmax(sens + spec)])
