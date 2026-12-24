"""Metrics on very many bootstrap samples of the patients at once.

A sample is stored as the number of copies of every patient. The QWK and the macro F1-score follow from the
confusion tables of the patients, the NLL from their sums, the AUROC from the pairs that each two patients
form, and the AUPRC from the cases of every patient at or above each score, so that a few matrix products
give thousands of samples. The values equal those of evaluation/metrics.py on the resampled records
(tests/test_metrics.py).

Every function in STATISTICS takes one weight per network, the probabilities (records, networks, classes), the
decisions (records, networks), the labels and the patient of every record as a number from 0. It returns a
function from copies (samples, patients) to the weighted sum of the metric over the networks. With positive
weights for one method and negative ones for another, this is their difference. Undefined values are NaN.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

Statistic = Callable[[np.ndarray], np.ndarray]


def sum_per_patient(x: np.ndarray, patient: np.ndarray) -> np.ndarray:
    """Sum of x over the records of every patient; the patients are numbered from 0."""
    total = np.zeros((patient.max() + 1, *x.shape[1:]))
    np.add.at(total, patient, x)
    return total


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.full(a.shape, np.nan), where=b > 0)


def _mean_of_defined(columns: list[np.ndarray]) -> np.ndarray:
    values = np.stack(columns, 1)
    return _ratio(np.nansum(values, 1), np.isfinite(values).sum(1))


def _kappa(tables: np.ndarray) -> np.ndarray:
    k = tables.shape[-1]
    cost = (np.arange(k)[:, None] - np.arange(k)) ** 2
    chance = np.einsum("smi,ij,smj->sm", tables.sum(3), cost, tables.sum(2)) / tables.sum((2, 3))
    return 1 - _ratio((tables * cost).sum((2, 3)), chance)


def _macro_f1(tables: np.ndarray) -> np.ndarray:
    hit, actual, predicted = np.einsum("smii->smi", tables), tables.sum(3), tables.sum(2)
    present = actual > 0
    return (2 * hit / np.maximum(actual + predicted, 1) * present).sum(2) / present.sum(2)


def _from_tables(score: Callable[[np.ndarray], np.ndarray]) -> Callable[..., Statistic]:
    """A metric of the confusion table (samples, networks, labels, decisions)."""
    def prepare(weights, prob, decision, y, patient):
        k = prob.shape[2]
        tables = sum_per_patient(np.eye(k * k)[y[:, None] * k + decision], patient)
        flat = tables.reshape(len(tables), -1)
        return lambda copies: score((copies @ flat).reshape(len(copies), len(weights), k, k)) @ weights
    return prepare


def _nll(weights, prob, decision, y, patient) -> Statistic:
    loss = -np.log(np.clip(prob[np.arange(len(y)), :, y], 1e-12, 1.0)) @ weights
    total, records = sum_per_patient(loss, patient), np.bincount(patient)
    return lambda copies: copies @ total / (copies @ records)


def _classes(prob: np.ndarray) -> range:
    return range(1, 2) if prob.shape[2] == 2 else range(prob.shape[2])


def _auroc(weights, prob, decision, y, patient) -> Statistic:
    parts, n = [], patient.max() + 1
    for c in _classes(prob):
        pos, neg = np.flatnonzero(y == c), np.flatnonzero(y != c)
        score = prob[:, :, c]
        won = (np.sign(score[pos][:, None] - score[neg]) + 1) / 2 @ weights  # ties count one half
        pairs = np.zeros((n, n))
        np.add.at(pairs, (patient[pos][:, None], patient[neg][None]), won)
        parts.append((pairs, np.bincount(patient[pos], minlength=n), np.bincount(patient[neg], minlength=n)))
    return lambda copies: _mean_of_defined([
        _ratio(((copies @ pairs) * copies).sum(1), (copies @ pos) * (copies @ neg)) for pairs, pos, neg in parts])


def _auprc(weights, prob, decision, y, patient) -> Statistic:
    parts, n = [], patient.max() + 1
    for c in _classes(prob):
        curves = []
        for m in range(len(weights)):
            order = np.argsort(-prob[:, m, c], kind="stable")
            last = np.r_[np.flatnonzero(np.diff(prob[order, m, c])), len(y) - 1]  # tied cases enter together
            seen = np.cumsum(np.eye(n)[patient[order]], 0)[last]
            hits = np.cumsum(np.eye(n)[patient[order]] * (y[order] == c)[:, None], 0)[last]
            steps = np.diff(hits, axis=0, prepend=0)
            useful = steps.any(1)
            curves.append([x[useful].T.astype(np.float32) for x in (steps, hits, seen)])  # whole numbers, so nothing is lost
        parts.append((curves, np.bincount(patient[y == c], minlength=n), np.bincount(patient[y != c], minlength=n)))

    def area(copies, steps, hits, seen):
        new, found, all_ = ((copies @ x).astype(float) for x in (steps, hits, seen))
        return (new * found / np.maximum(all_, 1)).sum(1)

    def value(copies):
        whole, columns = copies.astype(np.float32), []
        for curves, pos, neg in parts:
            area_sum = np.stack([area(whole, *curve) for curve in curves], 1) @ weights
            columns.append(_ratio(area_sum, copies @ pos * (copies @ neg > 0) if prob.shape[2] == 2 else copies @ pos))
        return _mean_of_defined(columns)
    return value


STATISTICS: dict[str, Callable[..., Statistic]] = {
    "qwk": _from_tables(_kappa), "macro_f1": _from_tables(_macro_f1), "nll": _nll, "auroc": _auroc, "auprc": _auprc,
}
