"""How large is the field of a photograph? Distance between optic disc and fovea in image widths.

    python -I run.py preprocessing.measure_field

WIDE_FIELD_SHARE in preprocessing/images.py comes from here: it is the ratio between the wide-field photographs of
the paired set and the photographs that train the encoder. The disc is the brightest compact spot, and the fovea the
darkest smooth spot on its temporal side, within the distances that are plausible for the kind of photograph. Only eyes
without DR are measured, because lesions look like both. Writes results/audit/field_scale.csv and one sheet per group
with every measurement drawn into the photograph, so that it can be checked by eye.
"""
from __future__ import annotations

import argparse

import cv2
import numpy as np
import pandas as pd

from preprocessing.images import WIDE_FIELD_SHARE, crop_field_of_view, pad_to_square, read_image, resize
from utils.config import config_from_args, resolve

SIDE, PER_GROUP, COLUMNS = 500, 48, 8
WIDE, ORDINARY = (0.10, 0.24, 0.02), (0.28, 0.55, 0.05)  # shortest and longest distance, blur that brings out the disc


def measure(image: np.ndarray, eye: str, low: float, high: float, spot: float) -> tuple[tuple[int, int], tuple[int, int], float]:
    """Disc and fovea in a SIDE x SIDE photograph and their distance; an unknown ``eye`` follows from the place of the disc."""
    offset, x = np.arange(SIDE) + 0.5 - SIDE / 2, image.astype(np.float32)
    radius = np.hypot(offset[:, None], offset[None]) / SIDE
    blur = lambda channel, size: cv2.GaussianBlur(channel, (0, 0), size * SIDE)
    # Contrast to the surroundings, so that a bright rim does not win.
    bright = blur(x[..., :2].mean(2), spot) - blur(x[..., :2].mean(2), 5 * spot)
    middle = (np.abs(offset[:, None]) < 0.16 * SIDE) & (radius < 0.46)
    dy, dx = np.unravel_index(np.argmax(np.where(middle, bright, -np.inf)), bright.shape)
    temporal = 1 if (eye or ("L" if dx < SIDE / 2 else "R")) == "L" else -1
    down, side = (np.mgrid[:SIDE, :SIDE] - np.array([dy, dx])[:, None, None]) / SIDE
    distance = np.hypot(down, side)
    plausible = (distance > low) & (distance < high) & (temporal * side > 0.8 * distance) & (radius < 0.45)
    plausible &= (down > -0.1 * distance) & (down < 0.35 * distance)
    dark = blur(x[..., 1], 0.6 * spot) - blur(x[..., 1], 3 * spot)
    fy, fx = np.unravel_index(np.argmin(np.where(plausible, dark, np.inf)), dark.shape)
    return (int(dx), int(dy)), (int(fx), int(fy)), float(distance[fy, fx])


def groups(table: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, tuple[float, float, float]]]:
    healthy = table[(table["dr"] == "0") & (table["fundus_path"] != "")]
    paired, training = healthy[healthy["role"] == "paired"], healthy[(healthy["role"] == "fundus") & (healthy["split"] == "train")]
    wide = paired["field"] == "wide"
    return {"paired_wide": (paired[wide], WIDE), "paired_ordinary": (paired[~wide], ORDINARY)} | {
        f"{name}_training": (part, ORDINARY) for name, part in training.groupby("dataset")
    }


def drawn(image: np.ndarray, disc: tuple[int, int], fovea: tuple[int, int], text: str) -> np.ndarray:
    image = image.copy()
    for place, colour in ((disc, (0, 255, 0)), (fovea, (0, 255, 255))):
        cv2.circle(image, place, 14, colour, 3)
    cv2.putText(image, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.resize(image, (190, 190), interpolation=cv2.INTER_AREA)


def main(cfg: dict) -> pd.DataFrame:
    table = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False)
    raw, folder, rows = resolve(cfg["paths"]["raw"]), resolve("results/audit"), []
    folder.mkdir(parents=True, exist_ok=True)
    for group, (part, search) in groups(table).items():
        cells = []
        for v in part.sample(min(PER_GROUP, len(part)), random_state=0).itertuples():
            image = resize(pad_to_square(crop_field_of_view(read_image(raw / v.fundus_path))), SIDE)
            disc, fovea, distance = measure(image, v.eye, *search)
            rows.append({"group": group, "image": v.fundus_path, "distance": distance})
            cells.append(drawn(image, disc, fovea, f"{len(cells) + 1}: {distance:.3f}"))
        if cells:
            cells += [np.zeros_like(cells[0])] * (-len(cells) % COLUMNS)
            sheet = np.vstack([np.hstack(cells[i : i + COLUMNS]) for i in range(0, len(cells), COLUMNS)])
            (folder / f"field_{group}.png").write_bytes(cv2.imencode(".png", sheet[..., ::-1])[1].tobytes())
    result = pd.DataFrame(rows)
    result.to_csv(folder / "field_scale.csv", index=False)
    return result


if __name__ == "__main__":
    _, config = config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    found = main(config)
    print(found.groupby("group", sort=False)["distance"].agg(["size", "median", "mean", "std"]).round(3).to_string())
    training = found.loc[found["group"].str.endswith("_training"), "distance"].median()
    share = found.loc[found["group"] == "paired_wide", "distance"].median() / training
    print(f"part of a wide-field photograph at the scale of the training photographs: {share:.3f} (used: {WIDE_FIELD_SHARE})")
