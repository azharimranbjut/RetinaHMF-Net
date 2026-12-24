"""How much of each label can be read off without looking at the retina?

    python -I run.py preprocessing.audit_shortcuts

A small random forest predicts every label from cues that contain no anatomy: the size of
the published file, the background around the retina, and in the paired set the patient
number and the kind of camera. An AUROC well above 0.5 means that a network could score by
recognising the acquisition. The background is measured on the published images and again
after the harmonisation of preprocessing/images.py. Photographs are cropped to the field of
view in both cases, because their background is defined by it. Writes results/audit/shortcuts.csv.

One more label asks whether the harmonised images still show which kind of camera took
them. It is read from the mean and the spread of the colours, in healthy eyes only, so that
no disease can give the answer.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from evaluation.metrics import auroc
from evaluation.statistical_analysis import bootstrap_ci
from preprocessing.images import (
    FUNDUS_SIZE, OCT_SIZE, crop_field_of_view, pad_to_square, read_image, resize,
)
from utils.config import config_from_args, resolve

LIMIT = 1000   # images per dataset
EDGE = 0.07    # share of the rows at the top and bottom of a B-scan that count as background
CAMERA = "wide-field camera"


def oct_background(image: np.ndarray) -> list[float]:
    n = round(EDGE * image.shape[0])
    top, bottom = image[:n].astype(np.float32), image[-n:].astype(np.float32)
    return [top.mean(), top.std(), (top == 0).mean(), bottom.mean(), bottom.std(), float(np.percentile(image, 5))]


def fundus_background(image: np.ndarray) -> list[float]:
    """Everything outside the aperture, and how the aperture is cut."""
    side = image.shape[0]
    offset = (np.arange(side) + 0.5) / side * 2 - 1
    outside = offset[:, None] ** 2 + offset[None] ** 2 > 0.97**2
    gray = image.max(2)
    return [gray[outside].mean(), (gray[outside] > 25).mean(), (gray[~outside] <= 12).mean()]


def tones(image: np.ndarray) -> list[float]:
    """Mean and spread of every channel where the image is not black."""
    pixels = image.reshape(-1, image.shape[2] if image.ndim == 3 else 1).astype(np.float32)
    lit = pixels[pixels.max(1) > 12]
    return [*lit.mean(0), *lit.std(0)] if len(lit) else [0.0] * (2 * pixels.shape[1])


def cues(path: Path, cached: np.ndarray, kind: str) -> dict[str, list[float]]:
    raw = read_image(path, gray=kind == "oct")
    h, w = raw.shape[:2]
    if kind == "oct":
        published, measure = resize(raw, OCT_SIZE), oct_background
    else:
        published, measure = resize(pad_to_square(crop_field_of_view(raw)), FUNDUS_SIZE), fundus_background
    return {
        "image size": [w, h, w / h],
        f"{kind} background, as published": measure(published),
        f"{kind} background, harmonised": measure(cached),
        f"{kind} tones, harmonised": tones(cached),
    }


def asked(label: str, population: str, cue: str) -> bool:
    """Which cue is tried for which label. Tones follow the disease too, so they only predict the camera."""
    if label == CAMERA:
        return population == "mixed block" and cue.endswith("harmonised")
    return not cue.endswith("tones, harmonised") and (population, cue) != ("wide-field eyes", "kind of camera")


def predictability(x: np.ndarray, y: np.ndarray, patient: np.ndarray) -> dict[str, float]:
    """AUROC of cross-validated predictions with a patient-level bootstrap interval.

    A cue with two values ranks the eyes itself. The forests of the five folds would give each value
    slightly different probabilities, and these ties, broken by the fold, would lower the AUROC.
    """
    if x.shape[1] == 1 and len(np.unique(x)) == 2:
        return bootstrap_ci(np.c_[-x, x].astype(float), y, patient, auroc, 200)
    prob = np.zeros((len(y), 2))
    for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, patient):
        forest = RandomForestClassifier(100, min_samples_leaf=5, class_weight="balanced", random_state=0)
        prob[test] = forest.fit(x[train], y[train]).predict_proba(x[test])
    return bootstrap_ci(prob, y, patient, auroc, 200)


def audit(table: pd.DataFrame, raw: Path, cache: Path, limit: int = LIMIT) -> pd.DataFrame:
    images = {kind: np.load(cache / f"{kind}.npy", mmap_mode="r") for kind in ("fundus", "oct") if (cache / f"{kind}.npy").exists()}
    table = table[table["split"] != "ood"].copy()
    table["any DR"] = table["dr"].map(lambda c: "" if c == "" else str(int("0" not in c.split("|"))))
    table["DME"] = table["dme"].map(lambda c: "" if c == "" else str(int(not {"0", "3", "4"} & set(c.split("|")))))
    healthy = (table["any DR"] == "0") & (table["DME"] == "0") & (table["stratum"] == "mixed")
    table[CAMERA] = np.where(healthy, np.where(table["field"] == "wide", "1", "0"), "")
    rows, cv2_threads = [], cv2.getNumThreads()
    cv2.setNumThreads(1)
    for dataset, part in table.groupby("dataset"):
        part = part.sample(min(limit, len(part)), random_state=0)
        groups: dict[str, np.ndarray] = {}
        with ThreadPoolExecutor(8) as pool:
            for kind, path_column, index_column in (("fundus", "fundus_path", "fundus_index"), ("oct", "oct_paths", "oct_indices")):
                if (part[path_column] == "").any():
                    continue
                paths = [raw / cell.split("|")[0] for cell in part[path_column]]
                cached = [images[kind][int(cell.split("|")[0])] for cell in part[index_column]]
                found = list(pool.map(cues, paths, cached, [kind] * len(paths)))
                groups |= {(f"{kind} {name}" if name == "image size" else name): np.array([f[name] for f in found]) for name in found[0]}
        populations = {"all": np.ones(len(part), dtype=bool)}
        if (part["stratum"] != "").any():
            wide = (part["field"] == "wide").to_numpy()
            groups |= {"patient number": part["patient_id"].astype(int).to_numpy()[:, None], "kind of camera": wide[:, None].astype(int)}
            populations |= {"mixed block": (part["stratum"] == "mixed").to_numpy(), "wide-field eyes": wide}
        for population, inside in populations.items():
            for task in ("any DR", "DME", CAMERA):
                keep = inside & (part[task] != "").to_numpy()
                y = part[task].to_numpy()[keep]
                if len(np.unique(y)) < 2 or min(np.unique(y, return_counts=True)[1]) < 10:
                    continue
                for name, x in groups.items():
                    if not asked(task, population, name):
                        continue
                    result = predictability(x[keep], y.astype(int), part["patient_id"].to_numpy()[keep])
                    rows.append({"dataset": dataset, "population": population, "label": task, "images": int(keep.sum()), "cue": name, **result})
    cv2.setNumThreads(cv2_threads)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    _, cfg = config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    manifest = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False)
    result = audit(manifest, resolve(cfg["paths"]["raw"]), resolve(cfg["paths"]["cache"]))
    target = resolve("results/audit/shortcuts.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    print(result.round(2).to_string(index=False))
