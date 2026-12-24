"""Turn the raw images named in a manifest into two memory-mapped uint8 arrays.

    python -I run.py preprocessing.build_cache

Reads  metadata/raw_manifest.csv     (written by preprocessing/build_manifest.py)
Writes datasets/cache/fundus.npy, datasets/cache/oct.npy, metadata/unified_manifest.csv

A wide-field photograph is stored twice: its central part, which shows the retina at the scale of
all other photographs (column fundus_index), and the whole of it (fundus_whole_index), which only
the runs with data.wide_field=whole read. For all other photographs both columns agree.

Training images with the fingerprint of an evaluation image are removed, and of several training
images with one fingerprint a single one stays. A copy that was saved again can differ in a few
bits of the fingerprint; the known ones are listed in HIDDEN_COPIES.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from preprocessing.images import FUNDUS_SIZE, OCT_SIZE, average_hash, prepare_fundus, prepare_oct, read_image
from utils.config import config_from_args, resolve


# Copies that the fingerprints miss, because the image was saved again, moved or made darker. A comparison of
# the fine detail of all images found them, and matched image points confirmed every pair.
HIDDEN_COPIES = {
    "ddr": (
        # test photographs that also occur in the training or validation part
        "20170422195603994", "20170426133913159", "20170426134444480", "20170426134639089", "20170426134827493",
        "007-2865-100", "007-5977-300", "007-7238-400",
        # photographs of the validation part (stage 3) that also occur in the training part (stage 1)
        "20170324143921857", "20170324144131476", "20170324144203455", "20170324144203614", "20170324144240446",
        "20170324144241048", "20170329100407573",
    ),
    "octdl": (  # four scans, each filed under two patients with two diagnoses
        "dme_2707950_2", "rvo_8574936_4", "dme_5743197_1", "rvo_3144603_2", "dme_5743197_2", "rvo_3144603_1",
        "no_8506973_2", "rvo_7021526_2",
    ),
}


def build_array(images: list[tuple[str, bool]], root: Path, target: Path, kind: str, workers: int) -> tuple[np.ndarray, list[str]]:
    """Write one image per row and return which rows are valid plus their fingerprints.

    An image is a path and a flag, which says that only the central field of the photograph is kept.
    """
    size = FUNDUS_SIZE if kind == "fundus" else OCT_SIZE
    shape = (len(images), size, size, 3) if kind == "fundus" else (len(images), size, size)
    tmp = target.with_suffix(".tmp.npy")
    array = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    valid, prints = np.zeros(len(images), dtype=bool), [""] * len(images)

    def work(i: int) -> None:
        path, centre_only = images[i]
        try:
            raw = read_image(root / path, gray=kind == "oct")
            array[i] = prepare_fundus(raw, centre_only) if kind == "fundus" else prepare_oct(raw)
            prints[i] = average_hash(array[i])
            valid[i] = True
        except (ValueError, OSError, cv2.error) as error:
            print(f"skipped {path}: {error}")

    # OpenCV releases the GIL, so threads scale and share the memory map.
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as pool:
        list(tqdm(pool.map(work, range(len(images))), total=len(images), desc=kind, mininterval=5))
    array.flush()
    del array
    tmp.replace(target)
    return valid, prints


def separate_lookalikes(images: np.ndarray, prints: list[str]) -> list[str]:
    """Let images share a fingerprint only if their pixels agree too."""
    groups: dict[str, list[int]] = {}
    for i, mark in enumerate(prints):
        if mark:
            groups.setdefault(mark, []).append(i)
    out = list(prints)
    for mark, members in groups.items():
        kinds: list[np.ndarray] = []
        for i in members if len(members) > 1 else ():
            image = images[i].astype(np.int16)
            match = next((k for k, first in enumerate(kinds) if np.abs(image - first).mean() < 4), len(kinds))
            if match == len(kinds):
                kinds.append(image)
            out[i] = f"{mark}-{match}"
    return out


def drop_copies(table: pd.DataFrame) -> pd.DataFrame:
    """Remove training images that have a copy in an evaluation split, all but one of repeated training
    images, and every copy of an image that was published with different labels."""
    training = table["split"].isin(("train", "fuse", "val", "dev"))
    drop = pd.Series(False, index=table.index)
    for column in ("fundus_hash", "oct_hash"):
        rows = table[(table[column] != "") & ~table["oct_indices"].str.contains("|", regex=False)]
        evaluated = rows.loc[~training[rows.index], column]
        for part in (rows[training[rows.index]], rows[~training[rows.index]]):
            group = part.groupby(column)
            drop[part.index] |= (group["dr"].transform("nunique") > 1) | (group["dme"].transform("nunique") > 1)
        part = rows[training[rows.index]]
        drop[part.index] |= part[column].isin(evaluated) | part.duplicated(column)
    if drop.any():
        print("copies removed:", table[drop].groupby(["dataset", "split"]).size().to_dict())
    return table[~drop]


def drop_hidden_copies(table: pd.DataFrame) -> pd.DataFrame:
    image = (table["fundus_path"] + table["oct_paths"]).map(lambda path: Path(path).stem)
    hidden = pd.Series(False, index=table.index)
    for dataset, names in HIDDEN_COPIES.items():
        hidden |= (table["dataset"] == dataset) & image.isin(names)
    if hidden.any():
        print("copies with another fingerprint removed:", table[hidden].groupby(["dataset", "split"]).size().to_dict())
    return table[~hidden]


def build(raw_manifest: Path, manifest: Path, cache: Path, root: Path, workers: int = 12) -> pd.DataFrame:
    table = pd.read_csv(raw_manifest, dtype=str, keep_default_na=False)
    cache.mkdir(parents=True, exist_ok=True)
    wide = set(table.loc[table["field"] == "wide", "fundus_path"])
    images = {
        "fundus": [(p, p in wide) for p in sorted({p for p in table["fundus_path"] if p})] + [(p, False) for p in sorted(wide)],
        "oct": [(p, False) for p in sorted({p for cell in table["oct_paths"] if cell for p in cell.split("|")})],
    }
    index: dict[str, dict[tuple[str, bool], str]] = {"fundus": {}, "oct": {}}
    prints: dict[tuple[str, bool], str] = {}
    for kind, wanted in images.items():
        if wanted:
            valid, marks = build_array(wanted, root, cache / f"{kind}.npy", kind, workers)
            marks = separate_lookalikes(np.load(cache / f"{kind}.npy", mmap_mode="r"), marks)
            index[kind] = {image: str(i) for i, image in enumerate(wanted) if valid[i]}
            prints |= dict(zip(wanted, marks))

    table["fundus_index"] = [index["fundus"].get((p, p in wide), "") for p in table["fundus_path"]]
    table["fundus_whole_index"] = [index["fundus"].get((p, False), "") for p in table["fundus_path"]]
    table["oct_indices"] = [
        "|".join(index["oct"][p, False] for p in cell.split("|") if (p, False) in index["oct"]) for cell in table["oct_paths"]
    ]
    table["fundus_hash"] = [prints.get((p, p in wide), "") for p in table["fundus_path"]]
    table["oct_hash"] = [prints.get((cell.split("|")[0], False), "") for cell in table["oct_paths"]]
    has_f, has_o = table["fundus_index"] != "", table["oct_indices"] != ""
    unreadable = ~(has_f | has_o)
    broken_pair = (table["role"] == "paired") & ~(has_f & has_o)
    if (unreadable | broken_pair).any():
        print(f"dropping {int((unreadable | broken_pair).sum())} rows whose images could not be read")
    table = drop_hidden_copies(drop_copies(table[~(unreadable | broken_pair)])).reset_index(drop=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(manifest, index=False)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-manifest", default="metadata/raw_manifest.csv")
    parser.add_argument("--workers", type=int, default=12)
    args, cfg = config_from_args(parser)
    result = build(
        resolve(args.raw_manifest), resolve(cfg["paths"]["manifest"]), resolve(cfg["paths"]["cache"]),
        resolve(cfg["paths"]["raw"]), args.workers,
    )
    print(result.groupby(["dataset", "role", "split"]).size().to_string())
