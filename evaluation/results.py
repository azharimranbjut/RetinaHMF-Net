"""Reads finished runs: one prediction per paired eye from cross-validation, averaged over seeds.

Paired eyes: the test folds of one seed are pooled, so every eye is predicted exactly
once by a model that never saw its patient. External sets: every fold model predicts
every record. In both cases the last array axis but one runs over the fitted models and
a reported value is the mean of the metric over these models.

Ranks and most likely classes come from the probabilities before the calibration. Every fold
fits its temperature on a few eyes, which would change the order of eyes from different folds.
Only ECE, Brier score and NLL judge the values themselves and use the calibrated probabilities.

Only the primary population is read unless primary=False.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.calibration import rescale
from evaluation.many_draws import STATISTICS
from evaluation.metrics import auprc, auroc, brier_score, expected_calibration_error, negative_log_likelihood, quadratic_kappa, selective_metrics
from evaluation.statistical_analysis import bootstrap_ci, draw_copies, judge_difference
from losses.label_space import VIEWS, Partition, aggregate
from training.retina_dataset import in_primary_population
from utils.config import resolve

Metric = Callable[[np.ndarray, np.ndarray, np.ndarray], float]  # probabilities (N, K), decisions (N,), labels (N,)


def _table(decision: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Correct, actual and predicted cases per class."""
    table = np.bincount(y * k + decision, minlength=k * k).reshape(k, k)
    return np.diag(table).astype(float), table.sum(1), table.sum(0)


def balanced_accuracy(prob: np.ndarray, decision: np.ndarray, y: np.ndarray) -> float:
    hit, actual, _ = _table(decision, y, prob.shape[1])
    return float((hit[actual > 0] / actual[actual > 0]).mean())


def macro_f1(prob: np.ndarray, decision: np.ndarray, y: np.ndarray) -> float:
    hit, actual, predicted = _table(decision, y, prob.shape[1])
    return float((2 * hit / np.maximum(actual + predicted, 1))[actual > 0].mean())


def recall_of(label: int) -> Metric:
    """Share of the cases of one class that are recognised: sensitivity for label 1 of a binary task, specificity for 0."""
    return lambda prob, decision, y: float((decision[y == label] == label).mean()) if (y == label).any() else float("nan")


def _error(prob: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (prob.argmax(1) != y).astype(int)


METRICS: dict[str, Metric] = {
    "accuracy": lambda p, d, y: float((d == y).mean()),
    "balanced_accuracy": balanced_accuracy,
    "macro_f1": macro_f1,
    "sensitivity": recall_of(1),
    "specificity": recall_of(0),
    "qwk": lambda p, d, y: quadratic_kappa(d, y, p.shape[1]),
    "auroc": lambda p, d, y: auroc(p, y),
    "auprc": lambda p, d, y: auprc(p, y),
    # Calibration and selective prediction use the most likely class, not the decision of a DME threshold.
    "ece": lambda p, d, y: expected_calibration_error(p.max(1), p.argmax(1) == y),
    "brier": lambda p, d, y: brier_score(p, y),
    "nll": lambda p, d, y: negative_log_likelihood(p, y),
    "aurc": lambda p, d, y: selective_metrics(1.0 - p.max(1), _error(p, y))["aurc"],
    "error_auroc": lambda p, d, y: selective_metrics(1.0 - p.max(1), _error(p, y))["error_auroc"],
}
LOWER_IS_BETTER = {"ece", "brier", "nll", "aurc"}
CALIBRATED = {"ece", "brier", "nll"}  # calculated after the calibration, all others before it


@dataclass
class Predictions:
    prob: np.ndarray          # (N, models, K), after the calibration
    raw: np.ndarray           # (N, models, K), before the calibration
    decision: np.ndarray      # (N, models), most likely class before the calibration, for DME the class after the threshold of each model
    uncertainty: np.ndarray   # (N, models)
    y: np.ndarray             # (N,), -1 where the label does not resolve the view
    patient: np.ndarray
    rows: np.ndarray
    extra: dict[str, np.ndarray]
    models_per_seed: int = 1

    def labelled(self) -> Predictions:
        return self.subset(self.y >= 0)

    def subset(self, keep: np.ndarray) -> Predictions:
        return Predictions(self.prob[keep], self.raw[keep], self.decision[keep], self.uncertainty[keep], self.y[keep], self.patient[keep],
                           self.rows[keep], {k: v[keep] for k, v in self.extra.items()}, self.models_per_seed)

    def ensemble(self, calibrated: bool = False) -> np.ndarray:
        """Mean probability over the models, used by the tests that need one score per eye."""
        return (self.prob if calibrated else self.raw).mean(1)

    def packed(self, calibrated: bool = False) -> np.ndarray:
        """(N, models, K + 1): probabilities and decision side by side, so that a bootstrap resamples both."""
        return np.concatenate([self.prob if calibrated else self.raw, self.decision[..., None]], 2)


def finished_seeds(cfg: dict, name: str) -> list[int]:
    folder, folds = resolve(cfg["paths"]["results"]) / name, cfg["data"]["folds"]
    seeds = sorted(int(p.name.removeprefix("seed")) for p in folder.glob("seed*"))
    return [s for s in seeds if all((folder / f"seed{s}" / f"fold{f}" / "training.json").exists() for f in range(folds))]


def load(cfg: dict, name: str, task: str, set_name: str = "paired", condition: str = "complete",
         seeds: list[int] | None = None, primary: bool = True) -> Predictions | None:
    """Predictions of one finished run, or None if there are none for this task and set."""
    folder, folds = resolve(cfg["paths"]["results"]) / name, range(cfg["data"]["folds"])
    view, models = evaluated_classes(cfg, task, set_name), []
    for seed in finished_seeds(cfg, name) if seeds is None else seeds:
        parts = [_read(folder / f"seed{seed}" / f"fold{f}" / f"{set_name}__{condition}.npz", task, view) for f in folds]
        if any(p is None for p in parts):
            return None
        models += [_join(parts)] if set_name == "paired" else parts
    if not models:
        return None
    rows = models[0]["rows"]
    if any(not np.array_equal(m["rows"], rows) for m in models):
        raise ValueError(f"{name}: the runs were tested on different records")
    stack = lambda key: np.stack([m[key] for m in models], 1)
    raw, decision = stack("raw"), stack("decision")
    extra = [k for k in models[0] if k not in ("rows", "patient", "prob", "raw", "decision", "uncertainty", "y")]
    pred = Predictions(
        stack("prob"), raw, raw.argmax(2) if raw.shape[2] > 2 else decision, stack("uncertainty"), models[0]["y"], models[0]["patient"], rows,
        {k: stack(k) for k in extra}, 1 if set_name == "paired" else len(folds),
    )
    return pred.subset(_primary_rows(cfg)[rows]) if primary else pred


def evaluated_classes(cfg: dict, task: str, set_name: str) -> Partition | None:
    """The classes in which a test set is evaluated, None if it has no labels for the task."""
    e = cfg["evaluation"]
    views = e["paired_views"] if set_name == "paired" else next(s["views"] for s in e["external_sets"] if s["name"] == set_name)
    return VIEWS[views[task]] if task in views else None


def before_calibration(arrays, task: str, view: Partition) -> np.ndarray:
    """Probabilities of the evaluated classes from a stored file, without the temperature."""
    raw = arrays[f"raw_{task}_alpha" if f"raw_{task}_alpha" in arrays else f"raw_{task}_prob"]
    raw = raw / raw.sum(1, keepdims=True)
    return raw if raw.shape[1] == len(view) else aggregate(raw, view)  # late fusion stores the evaluated classes, all others the fine ones


def _primary_rows(cfg: dict) -> np.ndarray:
    return in_primary_population(record_groups(cfg)["stratum"], cfg)


def record_groups(cfg: dict) -> pd.DataFrame:
    """Stratum, field and fold of every manifest row."""
    return _record_groups(resolve(cfg["paths"]["manifest"]))


@lru_cache(maxsize=4)
def _record_groups(manifest: Path) -> pd.DataFrame:
    return pd.read_csv(manifest, dtype=str, keep_default_na=False, usecols=["stratum", "field", "fold"])


def _read(path: Path, task: str, view: Partition | None) -> dict[str, np.ndarray] | None:
    if view is None or not path.exists():
        return None
    with np.load(path) as data:
        if f"{task}_prob" not in data:
            return None
        out = {k.removeprefix(f"{task}_"): data[k] for k in data.files if k.startswith(f"{task}_")}
        out |= {k: data[k] for k in ("rows", "patient", "quality") if k in data}
        out["raw"] = before_calibration(data, task, view)
        kind = "alpha" if f"raw_{task}_alpha" in data else "prob"
        out["raw_uncertainty"] = rescale({f"{task}_{kind}": data[f"raw_{task}_{kind}"]}, task, 1.0)[1]
    return out


def _join(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    joined = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(joined["rows"])
    if len(np.unique(joined["rows"])) != len(order):
        raise ValueError("an eye was tested in more than one fold")
    return {k: v[order] for k, v in joined.items()}


def per_model(metric: Metric, packed: np.ndarray, y: np.ndarray) -> list[float]:
    return [metric(packed[:, m, :-1], packed[:, m, -1].astype(int), y) for m in range(packed.shape[1])]


def over_models(metric: Metric) -> Callable[[np.ndarray, np.ndarray], float]:
    """Average a metric over the model axis; the bootstrap then resamples patients only."""
    return lambda packed, y: float(np.mean(per_model(metric, packed, y)))


def summarise(pred: Predictions, metrics: list[str], replicates: int = 1000) -> dict[str, dict[str, float]]:
    """Mean over the models, SD over the seeds and a patient-level bootstrap interval.

    The ECE gets no interval. Resampled patients occur several times, which raises the ECE, so that
    its interval can miss the value itself.
    """
    p, out, none = pred.labelled(), {}, float("nan")
    for name in metrics:
        x, score = p.packed(name in CALIBRATED), over_models(METRICS[name])
        out[name] = {"estimate": score(x, p.y), "low": none, "high": none} if name == "ece" else bootstrap_ci(x, p.y, p.patient, score, replicates)
        seeds = np.reshape(per_model(METRICS[name], x, p.y), (-1, p.models_per_seed)).mean(1)
        out[name]["sd"] = float(np.std(seeds, ddof=1)) if len(seeds) > 1 else none
    return out


def compare(a: Predictions, b: Predictions, metrics: Sequence[str], replicates: int = 2000) -> dict[str, dict[str, float]]:
    """Differences a - b on the same patients; positive means a is better."""
    return _weighted_sum([(1.0, a), (-1.0, b)], metrics, replicates)


def compare_gains(a: tuple[Predictions, Predictions], b: tuple[Predictions, Predictions], metrics: Sequence[str],
                  replicates: int = 2000) -> dict[str, dict[str, float]]:
    """What a[1] gains over a[0] minus what b[1] gains over b[0], on the same patients."""
    return _weighted_sum([(1.0, a[1]), (-1.0, a[0]), (-1.0, b[1]), (1.0, b[0])], metrics, replicates)


def _weighted_sum(methods: list[tuple[float, Predictions]], metrics: Sequence[str], replicates: int) -> dict[str, dict[str, float]]:
    """Sum of weight times metric over the methods, each of them the mean over its models."""
    methods = [(w, p.labelled()) for w, p in methods]
    first = methods[0][1]
    if any(not np.array_equal(p.rows, first.rows) for _, p in methods):
        raise ValueError("the methods must be tested on the same records")
    weights = np.concatenate([np.full(p.raw.shape[1], w / p.raw.shape[1]) for w, p in methods])
    decision = np.concatenate([p.decision for _, p in methods], 1).astype(int)
    patient, of_metric = np.unique(first.patient, return_inverse=True)[1], {}
    for m in metrics:
        prob = np.concatenate([p.prob if m in CALIBRATED else p.raw for _, p in methods], 1)
        of_metric[m] = STATISTICS[m](-weights if m in LOWER_IS_BETTER else weights, prob, decision, first.y, patient)
    draws = [[value(copies) for value in of_metric.values()] for copies in draw_copies(first.patient, replicates)]
    everyone = np.ones((1, patient.max() + 1))
    return {m: judge_difference(value(everyone)[0], np.concatenate(d)) for (m, value), d in zip(of_metric.items(), zip(*draws))}
