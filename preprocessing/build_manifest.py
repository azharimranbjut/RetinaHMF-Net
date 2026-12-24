"""Write metadata/raw_manifest.csv: one row per eye (paired set), image or volume (all others).

    python -I run.py preprocessing.build_manifest

Labels keep the classes that each dataset really defines. A cell lists the fine classes
that are still possible ("1|2|3" = non-proliferative DR, grade not stated) and is empty
if nothing is known. Class numbers follow losses/label_space.py:

    dr    0 none, 1 mild, 2 moderate, 3 severe, 4 proliferative
    dme   0 normal, 1 oedema outside the centre, 2 centre involved, 3 CNV, 4 drusen

Splits
    cv         paired eyes, five patient-level folds
    train/val  stage 1 (encoders)
    fuse       unpaired images of the fusion stage, never seen by the encoders
    test       held-out part of a dataset that is also used for training
    external   datasets that no training step ever sees
    dev        external images for design choices, never reported as a result
    ood        images outside the scope of the task, used for uncertainty only
"""
from __future__ import annotations

import argparse
import hashlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from utils.config import config_from_args, resolve

COLUMNS = (
    "dataset", "role", "split", "fold", "stratum", "field", "patient_id", "eye", "fundus_path", "oct_paths", "dr", "dme", "gradable",
)
NO_DME, DME = "0|3|4", "1|2"
SHARES = {"train": 0.6, "fuse": 0.3, "val": 0.1}  # datasets without an official validation split
FOLDS = 5
KERMANY_CLASSES = {"CNV": "3", "DME": DME, "DRUSEN": "4", "NORMAL": "0"}
KERMANY_CODES = ("CNV", "DME", "DRUSEN", "NORMAL")  # integer labels of the parquet version
KERMANY_LIMIT = 10  # scans per patient and class
# Patients of the paired set with wide-field photographs. The owners do not publish the cameras, so all 406
# photographs were looked at.
WIDE_FIELD = frozenset((*range(1976, 1981), *range(1989, 2057)))
WITHOUT_PATIENT_NUMBERS = ("ddr", "idrid", "mmrdr_oct")  # patient_id holds the image name there, so patients cannot be counted


def table_of(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([dict.fromkeys(COLUMNS, "") | row for row in rows], columns=COLUMNS)


def read_table(path: Path) -> pd.DataFrame:
    reader = pd.read_excel if path.suffix == ".xlsx" else pd.read_csv
    out = reader(path, dtype=str, keep_default_na=False)
    return out.rename(columns=str.strip)


def only_folder(path: Path) -> Path:
    folders = [p for p in path.iterdir() if p.is_dir()]
    if len(folders) != 1:
        raise FileNotFoundError(f"expected one folder in {path}, found {len(folders)}")
    return folders[0]


def split_patients(table: pd.DataFrame, shares: dict[str, float], seed: int = 0) -> pd.Series:
    """Random split by patient, stratified by the label combination of each patient."""
    rng = np.random.default_rng(seed)
    kind = (table["dr"] + "/" + table["dme"]).groupby(table["patient_id"]).max()
    edges, split = np.cumsum(list(shares.values())), {}
    for _, patients in kind.groupby(kind):
        order = rng.permutation(patients.index.to_numpy())
        place = (np.arange(len(order)) + rng.uniform()) / len(order)  # random offset: small groups are not always "train"
        for patient, i in zip(order, np.minimum(np.searchsorted(edges, place, side="right"), len(shares) - 1)):
            split[patient] = list(shares)[i]
    return table["patient_id"].map(split)


# ---------------------------------------------------------------- paired fundus and OCT


def entered_twice(raw: Path, table: pd.DataFrame) -> set[str]:
    """Patient numbers that share a byte-identical image with another number.

    One of the two records pairs images of different eyes, and nothing tells which one it is.
    """
    owners: dict[str, set[str]] = {}
    for patient, fundus, scans in zip(table["patient_id"], table["fundus_path"], table["oct_paths"]):
        for path in (fundus, *scans.split("|")):
            owners.setdefault(hashlib.md5((raw / path).read_bytes()).hexdigest(), set()).add(patient)
    return {patient for shared in owners.values() if len(shared) > 1 for patient in shared}


def paired(raw: Path) -> pd.DataFrame:
    """Fundus photograph and OCT of the same eye.

    An eye enters only if both images exist. Unpaired images of this set are left out: their
    missing-modality pattern follows the diagnosis. Patients up to number 1400 are almost all
    healthy and were photographed with one camera; from 1950 on healthy and diseased eyes are
    mixed. The column ``stratum`` keeps the two apart, and the mixed part is the primary
    test population (see preprocessing/audit_shortcuts.py). It holds photographs of two kinds
    of cameras again, and the column ``field`` marks the wide-field ones.
    """
    root, eyes = only_folder(raw / "paired"), {}
    for kind, folder in (("fundus", "EYE FUNDUS"), ("oct", "OCT")):  # some names carry the wrong letter, the folder is right
        labels = read_table(root / f"{folder}.csv").set_index("Name")
        labels.index = labels.index.str.strip()
        for path in sorted((root / folder).rglob("*.jpg")):
            patient, side, _, number = path.stem.upper().split("_")
            eye = eyes.setdefault((patient, side), {"fundus": [], "oct": [], "dr": set(), "dme": set()})
            eye[kind].append((int(number), path.relative_to(raw).as_posix()))
            eye["dr"].add(labels.at[path.stem, "DR"].strip())
            eye["dme"].add(labels.at[path.stem, "DME"].strip())
    grades = {("0",): "0", ("NPDR",): "1|2|3", ("PDR",): "4"}  # anything else is unknown or contradictory
    table = table_of([
        dict(
            dataset="paired", role="paired", split="cv", stratum="mixed" if int(patient) >= 1950 else "early",
            field="wide" if int(patient) in WIDE_FIELD else "", patient_id=patient, eye={"OD": "R", "OI": "L", "OS": "L"}[side],
            fundus_path=min(eye["fundus"])[1], oct_paths="|".join(path for _, path in sorted(eye["oct"])),
            dr=grades.get(tuple(eye["dr"]), ""), dme={("0",): NO_DME, ("1",): DME}.get(tuple(eye["dme"]), ""),
        )
        for (patient, side), eye in sorted(eyes.items()) if eye["fundus"] and eye["oct"]
    ])
    repeated = entered_twice(raw, table)
    if repeated:
        print("paired set: patients dropped because another patient has the same image:", sorted(repeated))
        table = table[~table["patient_id"].isin(repeated)].reset_index(drop=True)
    strata = table["stratum"] + table["dr"] + table["dme"]
    strata = strata.where(strata.map(strata.value_counts()) >= FOLDS, "rare")
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0).split(table, strata, table["patient_id"])
    for fold, (_, rows) in enumerate(folds):
        table.loc[rows, "fold"] = str(fold)
    return table


# ---------------------------------------------------------------- fundus only


def ddr(raw: Path) -> pd.DataFrame:
    """Five DR grades; grade 5 means ungradable and serves as out-of-scope test images."""
    root, rows = raw / "ddr" / "DR_grading", []
    for part, split in (("train", "train"), ("valid", "fuse"), ("test", "test")):
        for line in (root / f"{part}.txt").read_text().splitlines():
            if not line.strip():
                continue
            name, grade = line.split()
            gradable = grade != "5"
            if not gradable and part != "test":
                continue
            rows.append(dict(
                dataset="ddr", role="fundus", split=split if gradable else "ood", patient_id=Path(name).stem,
                fundus_path=f"ddr/DR_grading/{part}/{name}", dr=grade if gradable else "", gradable=str(int(gradable)),
            ))
    table = table_of(rows)
    train = table["split"] == "train"
    table.loc[train, "split"] = split_patients(table[train], {"train": 0.9, "val": 0.1})
    return table


def idrid(raw: Path) -> pd.DataFrame:
    """DR grade and DME risk from hard exudates. Risk 1 (exudates far from the fovea) is no OCT-defined class."""
    root, rows = raw / "idrid" / "B. Disease Grading", []
    risk = {"0": NO_DME, "1": "", "2": DME}
    for letter, folder, part, split in (("a", "Training Set", "Training", "train"), ("b", "Testing Set", "Testing", "test")):
        labels = read_table(root / "2. Groundtruths" / f"{letter}. IDRiD_Disease Grading_{part} Labels.csv")
        for name, grade, dme in zip(labels["Image name"], labels["Retinopathy grade"], labels["Risk of macular edema"]):
            rows.append(dict(
                dataset="idrid", role="fundus", split=split, patient_id=f"{split}_{name.strip()}",
                fundus_path=f"idrid/{root.name}/1. Original Images/{letter}. {folder}/{name.strip()}.jpg",
                dr=grade.strip(), dme=risk[dme.strip()],
            ))
    table = table_of(rows)
    train = table["split"] == "train"
    table.loc[train, "split"] = split_patients(table[train], SHARES)
    return table


def deepdrid(raw: Path) -> pd.DataFrame:
    """External fundus set, two views per eye. The label column, not the file name, tells the eye."""
    root = only_folder(raw / "deepdrid") / "regular_fundus_images"
    rows = []
    for part, split in (("training", "dev"), ("validation", "external")):
        folder = root / f"regular-fundus-{part}"
        for r in read_table(folder / f"regular-fundus-{part}.csv").to_dict("records"):
            left = r["left_eye_DR_Level"] != ""
            rows.append(dict(
                split=split, patient_id=r["patient_id"], eye="L" if left else "R", gradable=r["Overall quality"],
                dr=r["left_eye_DR_Level"] if left else r["right_eye_DR_Level"],
                fundus_path=folder / "Images" / r["patient_id"] / f"{r['image_id']}.jpg",
            ))
    folder = root / "Online-Challenge1&2-Evaluation"
    quality = read_table(folder / "Challenge2_labels.xlsx").set_index("image_id")["Overall quality"]
    for name, grade in read_table(folder / "Challenge1_labels.xlsx")[["image_id", "DR_Levels"]].itertuples(index=False):
        patient, view = name.split("_")
        rows.append(dict(
            split="external", patient_id=patient, eye=view[0].upper(), gradable=quality[name], dr=grade,
            fundus_path=folder / "Images" / patient / f"{name}.jpg",
        ))
    return table_of([
        r | dict(dataset="deepdrid", role="fundus", fundus_path=r["fundus_path"].relative_to(raw).as_posix()) for r in rows
    ])


# ---------------------------------------------------------------- OCT only


def unpack_kermany(folder: Path) -> pd.DataFrame:
    """Choose training scans from the parquet files and store them as published JPEG files.

    Byte-identical copies are removed, together with every copy if they carry different
    classes. At most KERMANY_LIMIT scans per patient and class remain, evenly spread over
    the image numbers. The official test images are kept as they are.
    """
    import pyarrow.parquet as pq

    done = folder / "selection.csv"
    if done.exists():
        return read_table(done)

    def scan(path: Path) -> list[tuple]:
        out = []
        for batch in pq.ParquetFile(path).iter_batches(256, columns=["image", "label"]):
            for image, label in zip(batch["image"].to_pylist(), batch["label"].to_pylist()):
                out.append((path.name, image["path"], KERMANY_CODES[label], hashlib.md5(image["bytes"]).hexdigest()))
        return out

    shards = sorted((folder / "data").glob("*.parquet"))
    with ThreadPoolExecutor(4) as pool:
        found = [row for part in pool.map(scan, shards) for row in part]
    table = pd.DataFrame(found, columns=["shard", "name", "label", "md5"])
    parts = table["name"].str.extract(r"^([A-Z]+)-(\d+)-(\d+)\.jpeg$")
    if parts.isna().any(axis=None) or (parts[0] != table["label"]).any():
        raise ValueError("Kermany: a file name does not match its label")
    table["patient_id"], table["number"] = parts[1], parts[2].astype(int)
    table["part"] = np.where(table["shard"].str.startswith("test"), "test", "train")

    test, train = table[table["part"] == "test"], table[table["part"] == "train"].sort_values(["patient_id", "label", "number"])
    counts = {"published": len(train)}
    train = train[~train["patient_id"].isin(test["patient_id"]) & ~train["md5"].isin(test["md5"])]
    counts["without test patients"] = len(train)
    train = train[train.groupby("md5")["label"].transform("nunique") == 1].drop_duplicates("md5")
    counts["without copies"] = len(train)
    place, size = train.groupby(["patient_id", "label"]).cumcount(), train.groupby(["patient_id", "label"])["md5"].transform("size")
    # Position i of n is kept if it is the first one of its bin, which spreads the scans evenly.
    train = train[(size <= KERMANY_LIMIT) | (place * KERMANY_LIMIT // size != (place - 1) * KERMANY_LIMIT // size)]
    counts["at most ten per patient and class"] = len(train)
    print("Kermany training scans:", ", ".join(f"{v} {k}" for k, v in counts.items()), flush=True)

    chosen = pd.concat([train, test])
    names = chosen.groupby("shard")["name"].agg(set)

    def write(shard: str) -> None:
        target = folder / "images" / ("test" if shard.startswith("test") else "train")
        target.mkdir(parents=True, exist_ok=True)
        for batch in pq.ParquetFile(folder / "data" / shard).iter_batches(256, columns=["image"]):
            for image in batch["image"].to_pylist():
                if image["path"] in names[shard]:
                    (target / Path(image["path"]).name).write_bytes(image["bytes"])

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(write, names.index))
    chosen = chosen[["part", "name", "label", "patient_id"]]
    chosen.to_csv(done, index=False)
    return chosen


def kermany(raw: Path) -> pd.DataFrame:
    selection = unpack_kermany(raw / "kermany")
    table = table_of([
        dict(
            dataset="kermany", role="oct", split=part, patient_id=patient, dme=KERMANY_CLASSES[label],
            oct_paths=f"kermany/images/{part}/{name}",
        )
        for part, name, label, patient in selection.itertuples(index=False)
    ])
    train = table["split"] == "train"
    table.loc[train, "split"] = split_patients(table[train], SHARES)
    return table


def mmrdr_oct(raw: Path) -> pd.DataFrame:
    """Oedema absent, outside the centre or centre involved. No patient numbers are published."""
    root = raw / "mmrdr_oct" / "MMRDR-OCT"
    labels = read_table(root / "OCT.csv")
    classes = {"0": NO_DME, "1": "1", "2": "2"}
    table = table_of([
        dict(
            dataset="mmrdr_oct", role="oct", split="test" if Path(r["image"]).name.startswith("ts") else "train",
            patient_id=Path(r["image"]).stem, oct_paths=f"mmrdr_oct/{root.name}/img/{Path(r['image']).name}", dme=classes[r["grade"]],
        )
        for r in labels.to_dict("records")
    ])
    train = table["split"] == "train"
    table.loc[train, "split"] = split_patients(table[train], SHARES)
    return table


def octdl(raw: Path) -> pd.DataFrame:
    """External: oedema against normal. Four other diseases serve as out-of-scope images; AMD is left out."""
    rows = []
    for r in read_table(raw / "octdl" / "OCTDL_labels.csv").to_dict("records"):
        if r["disease"] == "AMD":
            continue
        inside = r["disease"] in ("DME", "NO")
        rows.append(dict(
            dataset="octdl", role="oct", split="external" if inside else "ood", patient_id=r["patient_id"],
            oct_paths=f"octdl/OCTDL/{r['disease']}/{r['file_name']}.jpg", dme={"DME": DME, "NO": "0"}.get(r["disease"], ""),
        ))
    return table_of(rows)


def duke(raw: Path) -> pd.DataFrame:
    """External: one row per volume, the only public test of slice pooling. Dry AMD counts as drusen."""
    root, rows = raw / "duke" / "Publication_Dataset", []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        group = folder.name.rstrip("0123456789")
        scans = sorted((folder / "TIFFs" / "8bitTIFFs").glob("*.tif"), key=lambda p: int(p.stem))  # 01 ... 09, 010, 011
        rows.append(dict(
            dataset="duke", role="oct", split="external", patient_id=folder.name,
            oct_paths="|".join(p.relative_to(raw).as_posix() for p in scans), dme={"NORMAL": "0", "AMD": "4", "DME": DME}[group],
        ))
    return table_of(rows)


ADAPTERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    f.__name__: f for f in (paired, ddr, idrid, deepdrid, kermany, mmrdr_oct, octdl, duke)
}


def build(raw: Path, names: list[str]) -> pd.DataFrame:
    parts = []
    for name in names:
        if not (raw / name / "SOURCE.json").exists():
            raise FileNotFoundError(f"{name} is not complete: python -I run.py preprocessing.download_datasets --only {name}")
        parts.append(ADAPTERS[name](raw))
    table = pd.concat(parts, ignore_index=True)
    images = [p for column in ("fundus_path", "oct_paths") for cell in table[column] if cell for p in cell.split("|")]
    missing = [p for p in images if not (raw / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed images do not exist, for example {missing[0]}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", nargs="*", default=list(ADAPTERS), choices=list(ADAPTERS), metavar="NAME")
    args, cfg = config_from_args(parser)
    result = build(resolve(cfg["paths"]["raw"]), args.sources)
    target = resolve("metadata/raw_manifest.csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(target, index=False)
    print(result.groupby(["dataset", "split"]).size().unstack(fill_value=0).to_string())
