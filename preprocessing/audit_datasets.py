"""Dataset audit required before training.

    python -I run.py preprocessing.audit_datasets

Writes results/audit/summary.csv, dr_by_dme.csv, duplicates.csv and audit.md, and fails
if a patient or a duplicated image appears in more than one split.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from losses.label_space import SPACES
from preprocessing.build_manifest import WITHOUT_PATIENT_NUMBERS
from utils.config import config_from_args, resolve


def describe_label(cell: str, names: tuple[str, ...]) -> str:
    return "unknown" if cell == "" else "|".join(names[int(float(i))] for i in cell.split("|"))


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, role, split), part in table.groupby(["dataset", "role", "split"]):
        scans = part["oct_indices"].map(lambda c: len(c.split("|")) if c else 0)
        rows.append(
            {
                "dataset": dataset, "role": role, "split": split, "records": len(part),
                "patients": "not published" if dataset in WITHOUT_PATIENT_NUMBERS else part["patient_id"].nunique(),
                "eyes": (part["patient_id"] + "_" + part["eye"]).nunique() if (part["eye"] != "").all() else "not recorded",
                "fundus_images": int((part["fundus_index"] != "").sum()), "oct_images": int(scans.sum()),
                "paired_eyes": int(((part["fundus_index"] != "") & (scans > 0)).sum()),
                "oct_per_eye": f"{scans[scans > 0].min()}-{scans[scans > 0].max()}" if (scans > 0).any() else "-",
                **{
                    f"{name}: {label}": count
                    for name, space in SPACES.items()
                    for label, count in part[name].map(lambda c, s=space: describe_label(c, s.classes)).value_counts().items()
                },
            }
        )
    out = pd.DataFrame(rows)
    counts = [c for c in out.columns if ": " in c]
    out[counts] = out[counts].fillna(0).astype(int)
    return out


def find_duplicates(table: pd.DataFrame) -> pd.DataFrame:
    """Rows that share a perceptual fingerprint, with a flag for split leakage."""
    parts = []
    for column in ("fundus_hash", "oct_hash"):
        marked = table[table[column] != ""]
        group = marked.groupby(column)
        size, splits = group[column].transform("size"), group["split"].transform("nunique")
        marked = marked.assign(kind=column.split("_")[0], fingerprint=marked[column], crosses_split=splits > 1)
        columns = ["kind", "fingerprint", "crosses_split", "dataset", "split", "role", "patient_id", "fundus_path", "oct_paths"]
        parts.append(marked.loc[size > 1, columns])
    return pd.concat(parts).sort_values(["kind", "fingerprint"])


def patient_leakage(table: pd.DataFrame) -> pd.DataFrame:
    splits = table.groupby(["dataset", "patient_id"])["split"].agg(lambda s: sorted(set(s)))
    return splits[splits.map(len) > 1].reset_index()


def audit(table: pd.DataFrame, folder: Path) -> bool:
    folder.mkdir(parents=True, exist_ok=True)
    summary, duplicates, leaks = summarise(table), find_duplicates(table), patient_leakage(table)
    paired = table[table["role"] == "paired"]
    joint = pd.crosstab(
        [paired["dataset"], paired["dr"].map(lambda c: describe_label(c, SPACES["dr"].classes))],
        paired["dme"].map(lambda c: describe_label(c, SPACES["dme"].classes)),
    )
    summary.to_csv(folder / "summary.csv", index=False)
    joint.to_csv(folder / "dr_by_dme.csv")
    duplicates.to_csv(folder / "duplicates.csv", index=False)
    crossing = duplicates[duplicates["crosses_split"]]
    lines = [
        "# Dataset audit", "",
        f"Effective multimodal sample size: **{int(summary['paired_eyes'].sum())} paired eyes** "
        f"from {paired.groupby('dataset')['patient_id'].nunique().sum()} patients.", "",
        "## Records", "", _markdown(summary.T.reset_index().rename(columns={"index": "field"})), "",
        "## DR grade by DME (paired eyes)", "", _markdown(joint.reset_index()), "",
        "## Integrity", "",
        f"- Patients in more than one split: {len(leaks)}",
        f"- Records sharing an image fingerprint: {len(duplicates)}",
        f"- Of these, fingerprints that cross a split: {crossing['fingerprint'].nunique()}",
    ]
    (folder / "audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return leaks.empty and crossing.empty


def _markdown(frame: pd.DataFrame) -> str:
    cell = lambda v: "" if pd.isna(v) else str(v).replace("|", " or ")  # a label set such as Normal|CNV would open new columns
    head = "| " + " | ".join(cell(c) for c in frame.columns) + " |"
    rule = "|" + "---|" * frame.shape[1]
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([head, rule, *body])


if __name__ == "__main__":
    _, cfg = config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    manifest = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False)
    if not audit(manifest, resolve("results/audit")):
        sys.exit("Audit failed: a patient or image crosses splits. See results/audit.")
