"""Two late-fusion references made from the finished unimodal runs; no training needed.

    python -I run.py experiments.late_fusion

For every task and fold one number w is chosen on the validation eyes by their likelihood:

    fusion_fixed_weight   p ~ p_fundus^w * p_oct^(1 - w),  w in {0, 0.05, ..., 1}
    fusion_best_single    the same with w in {0, 1}: the better modality of each task

A learned, sample-dependent fusion is worth its complexity only if it beats both. The
predictions are stored like those of any other run, so the tables and tests read them too. The weight
is fitted twice, for the probabilities before the calibration (raw_*) and for those after it, because
evaluation/results.py takes ranks and most likely classes from the first and ECE, Brier score and NLL
from the second.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluation.evaluate import decide
from evaluation.metrics import negative_log_likelihood, youden_threshold
from evaluation.results import before_calibration, finished_seeds
from losses.label_space import VIEWS
from utils.common import write_json
from utils.config import config_from_args, resolve

SOURCES = ("unimodal_fundus", "unimodal_oct")
WEIGHTS = {"fusion_fixed_weight": np.linspace(0, 1, 21), "fusion_best_single": np.array([0.0, 1.0])}


def pool(p_fundus: np.ndarray, p_oct: np.ndarray, w: float) -> np.ndarray:
    """Logarithmic opinion pool; it returns p_oct for w = 0 and p_fundus for w = 1."""
    log_p = w * np.log(np.clip(p_fundus, 1e-7, 1)) + (1 - w) * np.log(np.clip(p_oct, 1e-7, 1))
    p = np.exp(log_p - log_p.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def fit(p_fundus: np.ndarray, p_oct: np.ndarray, y: np.ndarray, grid: np.ndarray) -> tuple[float, float | None]:
    """Weight with the best likelihood and, for a binary task, the decision threshold of the pooled prediction."""
    known = y >= 0
    f, o, y = p_fundus[known], p_oct[known], y[known]
    w = float(min(grid, key=lambda w: negative_log_likelihood(pool(f, o, w), y)))
    return w, youden_threshold(pool(f, o, w)[:, 1], y) if f.shape[1] == 2 else None


def fuse_fold(folders: tuple[Path, Path], out: Path, grid: np.ndarray, views: dict[str, tuple]) -> dict[str, float]:
    """Fit the weights of one fold and write its pooled predictions for every test condition."""
    validation = [dict(np.load(f / "validation__complete.npz")) for f in folders]
    tasks = [k.removesuffix("_y") for k in validation[0] if k.endswith("_y") and k in validation[1]]
    fitted = {t: fit(*(v[f"{t}_prob"] for v in validation), validation[0][f"{t}_y"], grid) for t in tasks}
    before = {t: fit(*(before_calibration(v, t, views[t]) for v in validation), validation[0][f"{t}_y"], grid)[0] for t in tasks}
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted({"validation__complete.npz"} | {p.name for f in folders for p in f.glob("paired__*.npz")}):
        # A condition that removes a modality has no file for the model of that modality.
        parts = [dict(np.load(f / name)) if (f / name).exists() else None for f in folders]
        known = next(p for p in parts if p is not None)
        arrays = {"rows": known["rows"], "patient": known["patient"]}
        for t in tasks:
            if all(parts):
                if not np.array_equal(parts[0]["rows"], parts[1]["rows"]):
                    raise ValueError(f"{name}: the unimodal runs were tested on different eyes")
                p = pool(parts[0][f"{t}_prob"], parts[1][f"{t}_prob"], fitted[t][0])
                raw = pool(*(before_calibration(part, t, views[t]) for part in parts), before[t])
            else:
                p, raw = known[f"{t}_prob"], before_calibration(known, t, views[t])
            entropy = -(p * np.log(np.clip(p, 1e-12, 1))).sum(1) / np.log(p.shape[1])
            arrays |= {f"{t}_prob": p, f"raw_{t}_prob": raw, f"{t}_decision": decide(p, fitted[t][1]), f"{t}_uncertainty": entropy, f"{t}_y": known[f"{t}_y"]}
        np.savez_compressed(out / name, **arrays)
    write_json(out / "training.json", {"weight_of_fundus": before, "weight_of_fundus_after_calibration": {t: w for t, (w, _) in fitted.items()}})
    return before


def main(cfg: dict) -> None:
    root = resolve(cfg["paths"]["results"])
    seeds = sorted(set(finished_seeds(cfg, SOURCES[0])) & set(finished_seeds(cfg, SOURCES[1])))
    if not seeds:
        raise SystemExit("run the group 'unimodal' of experiments.run_experiments first")
    views = {task: VIEWS[view] for task, view in cfg["evaluation"]["paired_views"].items()}
    for name, grid in WEIGHTS.items():
        chosen: dict[str, list[float]] = {}
        for seed in seeds:
            for fold in range(cfg["data"]["folds"]):
                part = Path(f"seed{seed}") / f"fold{fold}"
                for task, w in fuse_fold(tuple(root / s / part for s in SOURCES), root / name / part, grid, views).items():
                    chosen.setdefault(task, []).append(w)
        print(name, {t: f"weight of fundus {np.mean(w):.2f} ({min(w):.2f} to {max(w):.2f})" for t, w in chosen.items()})


if __name__ == "__main__":
    main(config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))[1])
