"""Locked evaluation: thresholds and temperatures come from validation data only."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluation.calibration import fit_temperature, rescale
from evaluation.metrics import full_report, youden_threshold
from losses.label_space import VIEWS, aggregate
from models.uncertainty_fusion import RULES
from training.engine import predict
from training.retina_dataset import Condition, RetinaStore
from utils.common import write_json


def robustness_conditions(severity: float) -> list[Condition]:
    out = [Condition(), Condition("missing_oct", oct=False), Condition("missing_fundus", fundus=False)]
    for kind in ("seen", "unseen"):
        out += [
            Condition(f"degraded_fundus_{kind}", fundus_severity=severity, corruption=kind),
            Condition(f"degraded_oct_{kind}", oct_severity=severity, corruption=kind),
            Condition(f"degraded_both_{kind}", fundus_severity=severity, oct_severity=severity, corruption=kind),
        ]
    return out


def fit_operating_point(pred: dict, store: RetinaStore, views: dict[str, str], coverage: float, calibrate: bool) -> dict:
    """Temperature, DME threshold and referral threshold from the validation eyes in ``pred``."""
    point = {}
    for task, name in views.items():
        if f"{task}_prob" not in pred:
            continue
        y = store.view(task, VIEWS[name])[pred["rows"]]
        tau = fit_temperature(pred, task, y, VIEWS[name]) if calibrate else 1.0
        fine, uncertainty = rescale(pred, task, tau)
        prob, known = aggregate(fine, VIEWS[name]), y >= 0
        entry = {"temperature": tau, "refer_above": float(np.quantile(uncertainty, coverage))}
        if prob.shape[1] == 2:
            entry["threshold"] = youden_threshold(prob[known, 1], y[known]) if calibrate else 0.5
        point[task] = entry
    return point


def decide(prob: np.ndarray, threshold: float | None) -> np.ndarray:
    """Predicted class: the most likely one, or DME against no DME at the validation threshold."""
    return prob.argmax(1) if threshold is None else (prob[:, 1] >= threshold).astype(int)


def score(pred: dict, store: RetinaStore, point: dict, views: dict[str, str]) -> tuple[dict, dict]:
    """Metrics of the primary population, plus the calibrated predictions of all eyes for the statistics scripts."""
    rows = pred["rows"]
    report, arrays = {}, {"rows": rows, "patient": store.patient[rows]}
    for task, name in views.items():
        if task not in point:
            continue
        fine, uncertainty = rescale(pred, task, point[task]["temperature"])
        prob, y = aggregate(fine, VIEWS[name]), store.view(task, VIEWS[name])[rows]
        threshold = point[task].get("threshold") if prob.shape[1] == 2 else None
        arrays |= {
            f"{task}_prob": prob, f"{task}_decision": decide(prob, threshold), f"{task}_uncertainty": uncertainty, f"{task}_y": y,
        }
        for extra in ("conflict", "reliability", "contributions"):
            arrays[f"{task}_{extra}"] = pred[f"{task}_{extra}"]
        kind = "alpha" if f"{task}_alpha" in pred else "prob"
        arrays[f"raw_{task}_{kind}"] = pred[f"{task}_{kind}"]  # fine classes before calibration, which can so be repeated without training
        if "quality" in pred:
            arrays["quality"] = pred["quality"]
        known = (y >= 0) & store.primary[rows]
        if known.sum() < 2:
            continue
        report[task] = {"view": name, "n": int(known.sum())} | full_report(prob[known], y[known], uncertainty[known], threshold)
        refer = uncertainty[known] > point[task]["refer_above"]
        wrong = prob[known].argmax(1) != y[known]
        report[task] |= {
            "referred_fraction": float(refer.mean()),
            "accuracy_after_referral": float(1 - wrong[~refer].mean()) if (~refer).any() else float("nan"),
            "mean_uncertainty": float(uncertainty[known].mean()),
        }
    return report, arrays


def evaluate_run(cfg: dict, store: RetinaStore, model, new_source, folder: Path) -> dict:
    """``new_source()`` returns a freshly seeded image source, so every model is tested on
    exactly the same corrupted images."""
    d, e = cfg["data"], cfg["evaluation"]
    modalities = tuple(d["modalities"])

    def run(rows: np.ndarray, condition: Condition = Condition()) -> dict:
        return predict(model, store, rows, new_source(), condition, modalities, d["batch_eval"])

    def save(name: str, pred: dict, point: dict, task_views: dict[str, str]) -> dict:
        report, arrays = score(pred, store, point, task_views)
        np.savez_compressed(folder / f"{name}.npz", **arrays)
        return report

    def operating_point() -> tuple[dict, dict]:
        validation = run(store.validation_rows())
        return validation, fit_operating_point(validation, store, e["paired_views"], e["referral_coverage"], e["calibrate"])

    def test(name: str, spec: dict, rows: np.ndarray, condition: Condition, point: dict) -> dict:
        return save(f"{spec['name']}__{name}", run(rows, condition), point, spec["views"])

    folder.mkdir(parents=True, exist_ok=True)
    validation, point = operating_point()
    save("validation__complete", validation, point, e["paired_views"])  # read by experiments/late_fusion.py
    results = {"operating_point": point, "sets": {}}
    for spec in e["sets"] + (e["external_sets"] if e["external"] else []):
        rows = store.select(spec["role"], spec["split"], spec.get("dataset"))
        shown = {m for m in modalities if spec["role"] in ("paired", m)}
        if len(rows) == 0 or not shown:
            continue
        conditions = robustness_conditions(e["severity"]) if spec.get("robustness") else [Condition()]
        block = {}
        for condition in conditions:
            hidden = {m for m, on in (("fundus", condition.fundus), ("oct", condition.oct)) if not on}
            if not shown - hidden:
                continue  # a unimodal model has nothing left to look at
            block[condition.name] = test(condition.name, spec, rows, condition, point)
        if e["rules"] and spec.get("robustness") and hasattr(model, "fusion"):
            own = model.fusion.rule
            for name, model.fusion.rule in RULES.items():  # same weights, other rule, its own operating point
                block[f"rule_{name}"] = test(f"rule_{name}", spec, rows, Condition(), operating_point()[1])
            model.fusion.rule = own
        results["sets"][spec["name"]] = block
    write_json(folder / "metrics.json", results)
    return results


def headline(results: dict, name: str = "paired") -> str:
    block = results["sets"].get(name, {}).get("complete", {})
    dr, dme = block.get("dr", {}), block.get("dme", {})
    return "  ".join(
        f"{label} {source[key]:.3f}"
        for label, source, key in (
            ("DR-QWK", dr, "qwk"), ("DR-F1", dr, "macro_f1"), ("DR-AUROC", dr, "auroc"),
            ("DME-AUROC", dme, "auroc"), ("DME-F1", dme, "macro_f1"),
        )
        if key in source
    )
