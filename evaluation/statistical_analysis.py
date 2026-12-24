"""Patient-level bootstrap, paired tests and multiple-comparison control.

Both eyes or several scans of one patient are correlated, so the resampling unit is
always the patient. DeLong and McNemar assume independent samples; they are applied
to one randomly chosen record per patient (``one_per_patient``).
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import stats

Metric = Callable[[np.ndarray, np.ndarray], float]
PAIRED_REPLICATES = 1_000_000  # with 10,000, chance decided whether two corrected p-values near 0.05 were below it


def _clusters(patients: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(patients, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(np.bincount(inverse))[:-1])


def bootstrap_indices(patients: np.ndarray, replicates: int, seed: int = 0):
    """Yield record indices for each patient-level bootstrap replicate."""
    rng = np.random.default_rng(seed)
    clusters = _clusters(np.asarray(patients))
    for _ in range(replicates):
        picked = rng.integers(0, len(clusters), len(clusters))
        yield np.concatenate([clusters[i] for i in picked])


def draw_copies(patients: np.ndarray, replicates: int, seed: int = 0, at_once: int = 10_000):
    """The replicates of bootstrap_indices as copies of every patient, in parts of shape (replicates, patients)."""
    rng, n = np.random.default_rng(seed), len(np.unique(patients))
    for done in range(0, replicates, at_once):
        rows = min(at_once, replicates - done)
        picked = rng.integers(0, n, (rows, n)) + n * np.arange(rows)[:, None]
        yield np.bincount(picked.ravel(), minlength=rows * n).reshape(rows, n).astype(float)


def bootstrap_ci(
    prob: np.ndarray, y: np.ndarray, patients: np.ndarray, metric: Metric, replicates: int = 1000,
    level: float = 0.95, seed: int = 0,
) -> dict[str, float]:
    values = np.array([metric(prob[i], y[i]) for i in bootstrap_indices(patients, replicates, seed)])
    values = values[np.isfinite(values)]
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail]) if len(values) else (np.nan, np.nan)
    return {"estimate": float(metric(prob, y)), "low": float(low), "high": float(high)}


def judge_difference(difference: float, draws: np.ndarray) -> dict[str, float]:
    """Interval and two-sided p-value of a difference from its values on the bootstrap replicates."""
    draws = np.round(draws[np.isfinite(draws)], 12)  # a difference of zero must not get a sign from rounding
    low, high = np.quantile(draws, [0.025, 0.975])
    # The +1 keeps the p-value away from an impossible zero for a finite number of replicates.
    p = 2 * (min((draws <= 0).sum(), (draws >= 0).sum()) + 1) / (len(draws) + 1)
    return {"difference": float(difference), "low": float(low), "high": float(high), "p": float(min(p, 1.0))}


def one_per_patient(patients: np.ndarray, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort([rng.choice(c) for c in _clusters(np.asarray(patients))])


def _placements(scores: np.ndarray, positives: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Structural components of the AUROC (Sun and Xu's fast DeLong)."""
    pos, neg = scores[:, :positives], scores[:, positives:]
    m, n = pos.shape[1], neg.shape[1]
    rank_all = np.apply_along_axis(stats.rankdata, 1, scores)
    rank_pos = np.apply_along_axis(stats.rankdata, 1, pos)
    rank_neg = np.apply_along_axis(stats.rankdata, 1, neg)
    auc = rank_all[:, :m].sum(1) / (m * n) - (m + 1) / (2 * n)
    v_pos = (rank_all[:, :m] - rank_pos) / n
    v_neg = 1.0 - (rank_all[:, m:] - rank_neg) / m
    return auc, v_pos, v_neg


def delong_test(score_a: np.ndarray, score_b: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Paired comparison of two binary AUROCs on independent samples."""
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    n = len(y) - m
    if m < 2 or n < 2:
        return {"auc_a": np.nan, "auc_b": np.nan, "z": np.nan, "p": np.nan}
    auc, v_pos, v_neg = _placements(np.vstack([score_a, score_b])[:, order].astype(float), m)
    cov = np.cov(v_pos) / m + np.cov(v_neg) / n
    variance = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if variance <= 1e-18:
        z, p = 0.0, 1.0
    else:
        z = (auc[0] - auc[1]) / np.sqrt(variance)
        p = 2 * stats.norm.sf(abs(z))
    return {"auc_a": float(auc[0]), "auc_b": float(auc[1]), "z": float(z), "p": float(p)}


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on paired correct/incorrect outcomes."""
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    n = only_a + only_b
    p = 1.0 if n == 0 else float(stats.binomtest(min(only_a, only_b), n, 0.5).pvalue)
    return {"only_a": only_a, "only_b": only_b, "p": p}


def holm(p_values: list[float]) -> np.ndarray:
    """Holm-adjusted p-values in the original order."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(running, 1.0)
    return adjusted
