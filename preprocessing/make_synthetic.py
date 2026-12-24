"""Synthetic toy images for testing the software. NOT data for any reported result.

The drawings imitate the information structure of the real problem: red dots on the
fundus follow the DR grade, dark cysts in the OCT follow DME, and each modality shows
only a weak hint of the other task. The labels copy the mixed granularity of the
public datasets: exact DR grades on unpaired fundus images, four-class and
centre-involvement labels on unpaired OCT, coarse labels on paired eyes.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from preprocessing.build_manifest import COLUMNS
from preprocessing.images import WIDE_FIELD_SHARE


def draw_fundus(rng: np.random.Generator, grade: int, dme: int, size: int = 160) -> np.ndarray:
    image = np.zeros((size, size, 3), np.uint8)
    centre = size // 2
    cv2.circle(image, (centre, centre), int(size * 0.47), (190, 95, 45), -1)
    cv2.circle(image, (int(size * 0.72), centre), size // 14, (245, 215, 150), -1)
    for _ in range(int(rng.poisson(9 * grade))):
        angle, radius = rng.uniform(0, 2 * np.pi), size * 0.4 * np.sqrt(rng.uniform())
        point = (int(centre + radius * np.cos(angle)), int(centre + radius * np.sin(angle)))
        cv2.circle(image, point, int(rng.integers(3, 5)), (110, 15, 15), -1)
    if dme and rng.uniform() < 0.5:
        for _ in range(4):
            cv2.circle(image, tuple(int(v) for v in rng.normal(centre, size * 0.06, 2)), 2, (250, 240, 150), -1)
    return np.clip(image + rng.normal(0, 6, image.shape), 0, 255).astype(np.uint8)


def widen(image: np.ndarray) -> np.ndarray:
    """The same fundus in the middle of a wide-field photograph."""
    side, seen = round(len(image) / WIDE_FIELD_SHARE), image.max(2) > 40
    out = np.zeros((side, side, 3), np.uint8)
    cv2.circle(out, (side // 2, side // 2), side // 2, (190, 95, 45), -1)
    first = (side - len(image)) // 2
    out[first : first + len(image), first : first + len(image)][seen] = image[seen]
    return out


def draw_oct(rng: np.random.Generator, state: int, size: int = 128) -> np.ndarray:
    """state follows losses.label_space: 0 normal, 1 cyst beside the centre, 2 central cysts, 3 CNV, 4 drusen."""
    ys, xs = np.mgrid[0:size, 0:size]
    surface = size * 0.4 + size * 0.05 * np.cos((xs / size - 0.5) * 2 * np.pi) - (state == 2) * size * 0.05
    depth = ys - surface
    image = 25 + 120 * ((depth > 0) & (depth < size * 0.3)) * (0.7 + 0.3 * np.sin(depth / 3))
    image = image.astype(np.float32)
    if state in (1, 2):
        middle = size / 2 if state == 2 else size * rng.choice([0.15, 0.85])
        for _ in range(int(rng.integers(2, 5))):
            axes = (int(rng.integers(5, 11)), int(rng.integers(4, 8)))
            cv2.ellipse(image, (int(rng.normal(middle, size * 0.06)), int(size * 0.5)), axes, 0, 0, 360, 12, -1)
    if state == 3:
        cv2.ellipse(image, (size // 2, int(size * 0.66)), (22, 9), 0, 0, 360, 230, -1)
    if state == 4:
        for x in range(20, size - 20, 22):
            cv2.circle(image, (x, int(size * 0.68)), 5, 200, -1)
    return np.clip(image * rng.normal(1, 0.15, image.shape), 0, 255).astype(np.uint8)


def make(root: Path, paired: int = 200, unpaired: int = 400, external: int = 40, seed: int = 0) -> pd.DataFrame:
    """Write PNG files and return a raw manifest covering every label situation."""
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []

    def save(name: str, image: np.ndarray) -> str:
        ok, data = cv2.imencode(".png", image if image.ndim == 2 else image[..., ::-1])
        assert ok
        data.tofile(str(root / "images" / name))
        return f"images/{name}"

    def add(**row) -> None:
        rows.append(dict.fromkeys(COLUMNS, "") | row)

    def eye(i: int, dataset: str, split: str, fold: str) -> None:
        grade = int(rng.choice(5, p=[0.3, 0.15, 0.2, 0.15, 0.2]))
        dme = int(rng.uniform() < (0.05, 0.15, 0.4, 0.6, 0.7)[grade])
        state = int(rng.integers(1, 3)) if dme else 0
        scans = [save(f"{dataset}_{i}_o{s}.png", draw_oct(rng, state)) for s in range(int(rng.integers(1, 4)))]
        fundus, wide = draw_fundus(rng, grade, dme), i // 2 % 3 == 0
        add(dataset=dataset, role="paired", split=split, fold=fold, patient_id=f"p{i // 2}", eye="LR"[i % 2], stratum="mixed" if i // 2 % 7 else "early",
            field="wide" if wide else "", fundus_path=save(f"{dataset}_{i}_f.png", widen(fundus) if wide else fundus), oct_paths="|".join(scans),
            dr={0: "0", 4: "4"}.get(grade, "1|2|3"), dme="1|2" if dme else "0|3|4")

    for i in range(paired):
        eye(i, "toy_paired", "cv", fold=str((i // 2) % 5))  # both eyes of a patient share a fold
    for i in range(external):
        eye(i, "toy_external", "external", fold="")
    for i in range(unpaired):
        split = {0: "val", 1: "test", 2: "fuse", 3: "fuse"}.get(i % 8, "train")
        grade, dme = int(rng.integers(5)), int(rng.uniform() < 0.5)
        add(dataset="toy_fundus", role="fundus", split=split, patient_id=f"f{i}",
            fundus_path=save(f"f_{i}.png", draw_fundus(rng, grade, dme)), dr=str(grade),
            dme="" if i % 3 else ("1|2" if dme else "0|3|4"))
        state = int(rng.integers(5))
        four_class = i % 2 == 0
        label = {0: "0", 1: "1|2", 2: "1|2", 3: "3", 4: "4"} if four_class else {1: "1", 2: "2"}
        add(dataset="toy_oct_four" if four_class else "toy_oct_centre", role="oct", split=split, patient_id=f"o{i}",
            oct_paths=save(f"o_{i}.png", draw_oct(rng, state)), dme=label.get(state, "0|3|4"))
    return pd.DataFrame(rows)
