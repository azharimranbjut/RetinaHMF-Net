"""Case study: a reading center that lets the model answer and sends uncertain eyes to a reader.

    python -I run.py experiments.case_study

Works on the paired eyes of the primary population. Every eye is read by the model that never saw
its patient, and the limit for the referral comes from the validation eyes of that model.

results/analysis/case_counts.csv   mean number of eyes per seed: referred, wrong, wrong but not referred. The task "either"
                                   looks at the whole eye: it is wrong if at least one answer is wrong, and it is
                                   referred if at least one answer is referred
results/analysis/case_differences.csv   full model minus another network in these numbers, with 95 % intervals of a
                                   patient-level bootstrap
results/analysis/case_eyes.csv     single eyes, chosen by the fixed rules in ``examples``
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from evaluation.many_draws import sum_per_patient
from evaluation.results import Predictions, finished_seeds, load
from evaluation.statistical_analysis import PAIRED_REPLICATES, draw_copies
from experiments.analyse import FULL, UNPAIRED_ONLY
from experiments.late_fusion import SOURCES
from utils.common import read_json
from utils.config import config_from_args, resolve

Events = dict[str, np.ndarray]  # (N, seeds) truth values per eye and seed


def referral(cfg: dict, name: str, task: str, pred: Predictions) -> np.ndarray:
    """(N, seeds): True where the uncertainty exceeds the limit of the model that read the eye."""
    out = np.zeros(pred.uncertainty.shape, bool)
    for i, seed in enumerate(finished_seeds(cfg, name)):
        for fold in range(cfg["data"]["folds"]):
            folder = resolve(cfg["paths"]["results"]) / name / f"seed{seed}" / f"fold{fold}"
            limit = read_json(folder / "metrics.json")["operating_point"][task]["refer_above"]
            with np.load(folder / "paired__complete.npz") as file:
                here = np.isin(pred.rows, file["rows"])
            out[here, i] = pred.uncertainty[here, i] > limit
    return out


def events(cfg: dict, name: str) -> dict[str, tuple[Predictions, Events]]:
    """What happens to every eye under the referral, for each task and for the whole eye."""
    found, whole = {}, {}
    for task in ("dr", "dme"):
        pred = load(cfg, name, task)
        if pred is None:
            continue
        # An answer without a reference label can be referred, but it is not counted as wrong.
        whole[task] = pred, referral(cfg, name, task, pred), (pred.decision != pred.y[:, None]) & (pred.y[:, None] >= 0)
        pred = pred.labelled()
        refer, wrong = referral(cfg, name, task, pred), pred.decision != pred.y[:, None]
        ill, called_ill = pred.y[:, None] > 0, pred.decision > 0
        found[task] = pred, answered(refer, wrong) | {
            "missed": ill & ~called_ill, "missed_and_not_referred": ill & ~called_ill & ~refer,
            "false_alarms": ~ill & called_ill, "false_alarms_and_not_referred": ~ill & called_ill & ~refer,
        }
    if len(whole) == 2:
        (pred, refer_dr, wrong_dr), (_, refer_dme, wrong_dme) = whole["dr"], whole["dme"]
        found["either"] = pred, answered(refer_dr | refer_dme, wrong_dr | wrong_dme)
    return found


def answered(refer: np.ndarray, wrong: np.ndarray) -> Events:
    return {"referred": refer, "wrong": wrong, "wrong_and_referred": wrong & refer, "wrong_and_not_referred": wrong & ~refer}


def counts(cfg: dict, name: str) -> list[dict]:
    """One line per task; all numbers are means over the seeds."""
    return [
        {"run": name, "task": task, "eyes": len(pred.y), "patients": len(np.unique(pred.patient))} | ({} if task == "either" else {"ill": int((pred.y > 0).sum())})
        | {event: float(hit.sum(0).mean()) for event, hit in found.items()}
        for task, (pred, found) in events(cfg, name).items()
    ]


def differences(cfg: dict, name: str, other: str, replicates: int) -> list[dict]:
    """Eyes of each event with the first network minus eyes with the second one, for a sample of the same size."""
    rows, second = [], events(cfg, other)
    for task, (pred, found) in events(cfg, name).items():
        gap = np.stack([found[e].mean(1) - second[task][1][e].mean(1) for e in found], 1)
        patient = np.unique(pred.patient, return_inverse=True)[1]
        total, eyes = sum_per_patient(gap, patient), np.bincount(patient)
        draws = np.concatenate([len(gap) * (copies @ total) / (copies @ eyes)[:, None] for copies in draw_copies(pred.patient, replicates)])
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        values = (np.round(x, 9) + 0.0 for x in (gap.sum(0), low, high))  # equal numbers of eyes must not get a sign from rounding
        rows += [{"b": other, "task": task, "event": e, "difference": d, "low": x, "high": y} for e, d, x, y in zip(found, *values)]
    return rows


def examples(cfg: dict, name: str = FULL) -> pd.DataFrame:
    """Rules fixed before the results were known. Probabilities are calibrated and are means over the seeds."""
    views = {"both": "complete", "fundus": "missing_oct", "oct": "missing_fundus"}
    dme = {v: load(cfg, name, "dme", condition=c) for v, c in views.items()}
    dr = {v: load(cfg, name, "dr", condition=c) for v, c in views.items()}
    p = {v: x.ensemble(calibrated=True)[:, 1] for v, x in dme.items()}
    y, grade = dme["both"].y, dr["both"].y
    table = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False).iloc[dme["both"].rows]
    late = dr["both"].ensemble(calibrated=True) @ np.arange(3) - grade  # expected level minus reference level
    within = lambda keep, value: int(np.flatnonzero(keep)[np.argmax(value[keep])])
    chosen = {
        "OCT adds most to the photograph (DME eye)": within(y == 1, p["both"] - p["fundus"]),
        "Least probable DME among the DME eyes": within(y == 1, -p["both"]),
        "Most probable DME among the eyes without DME": within(y == 0, p["both"]),
        "DR level underestimated most": within(grade >= 0, -late),
        "DR level overestimated most": within(grade >= 0, late),
        "Largest conflict between the images (DME)": within(y >= 0, dme["both"].extra["conflict"].mean(1)),
    }
    refer = {"dme": referral(cfg, name, "dme", dme["both"]), "dr": referral(cfg, name, "dr", dr["both"])}
    rows = []
    for rule, i in chosen.items():
        row = {"rule": rule, "patient": table["patient_id"].iloc[i], "eye": table["eye"].iloc[i], "reference_dr": int(grade[i]), "reference_dme": int(y[i])}
        for v in views:
            row[f"p_dme_{v}"] = p[v][i]
            row |= {f"p_{level}_{v}": x for level, x in zip(("no_dr", "npdr", "pdr"), dr[v].ensemble(calibrated=True)[i])}
        for task, pred in (("dme", dme["both"]), ("dr", dr["both"])):
            row |= {f"conflict_{task}": pred.extra["conflict"][i].mean(), f"uncertainty_{task}": pred.uncertainty[i].mean(),
                    f"referred_{task}": refer[task][i].mean(), f"wrong_{task}": (pred.decision[i] != pred.y[i]).mean() if pred.y[i] >= 0 else np.nan}
            row |= {f"reliability_{task}_{m}": x for m, x in zip(("fundus", "oct"), pred.extra["reliability"][i].mean(0))}
        rows.append(row | {"referred": (refer["dme"][i] | refer["dr"][i]).mean()})  # for at least one of both tasks
    return pd.DataFrame(rows)


def main(cfg: dict, replicates: int = PAIRED_REPLICATES) -> None:
    folder = resolve(cfg["paths"]["results"]).parent / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    names = [n for n in (*SOURCES, "fusion_concat", FULL, UNPAIRED_ONLY) if finished_seeds(cfg, n)]
    table = pd.DataFrame([row for n in names for row in counts(cfg, n)])
    table.to_csv(folder / "case_counts.csv", index=False)
    print(table.round(1).to_string(index=False))
    if FULL in names:
        pd.DataFrame([row for n in names if n != FULL for row in differences(cfg, FULL, n, replicates)]).to_csv(folder / "case_differences.csv", index=False)
        eyes = examples(cfg)
        eyes.to_csv(folder / "case_eyes.csv", index=False)
        print(eyes.round(2).T.to_string(header=False))


if __name__ == "__main__":
    main(config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))[1])
