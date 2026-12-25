"""The whole study with one command. Steps whose result exists are skipped, so it can be interrupted.

    python -I run.py experiments.reproduce
    python -I run.py experiments.reproduce --start tokens      # this step and everything after it again
    python -I run.py experiments.reproduce --list

Finished runs of the grid always stay. Delete results/runs first if the data, the encoders or the tokens
have changed, for example with --start tokens.

The download is about 26 GB. On a laptop with a GeForce RTX 4060 (8 GB), the six encoders took 3.4 hours,
the 1,170 fusion networks 3.6 hours with three workers, the 75 networks that are trained end to end from ImageNet weights
4.2 hours, the 90 that start from our encoders 3.3 hours, and the published models of models/published.py about 5 hours.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

from utils.config import ROOT


def encoder(modality: str, name: str, backbone: str) -> tuple[str, list[str], str]:
    """One more encoder of stage 1, which is only tested on images of one modality."""
    run = f"{modality}_{name}"
    command = ["training.pretrain", "--modality", modality, "--name", run, "--set", f"model.{modality}_backbone={backbone}"]
    return run, command, f"results/stage1_{run}.json"


def scratch(modality: str) -> tuple[str, list[str], str]:
    """Stage 1 for the anchor of FOCUS: a ResNet-18 from random weights, which needs more steps than a pretrained network."""
    run, steps = f"{modality}_scratch", {"fundus": 8000, "oct": 6000}[modality]
    command = ["training.pretrain", "--modality", modality, "--name", run, "--set", f"model.{modality}_backbone=resnet18", "model.pretrained=false",
               f"pretrain.{modality}={{steps: {steps}, batch: 64, lr: 5.0e-4, ema: 0.999, validate_every: 500}}"]
    return run, command, f"results/stage1_{run}.json"


# Name, module with its arguments, file that proves the step finished (None = the module skips finished parts itself or is quick).
STEPS: list[tuple[str, list[str], str | None]] = [
    ("download", ["preprocessing.download_datasets"], None),
    ("manifest", ["preprocessing.build_manifest"], "metadata/raw_manifest.csv"),
    ("cache", ["preprocessing.build_cache"], "metadata/unified_manifest.csv"),
    ("audit", ["preprocessing.audit_datasets"], None),
    ("shortcuts", ["preprocessing.audit_shortcuts"], "results/audit/shortcuts.csv"),
    ("field", ["preprocessing.measure_field"], "results/audit/field_scale.csv"),
    ("fundus", ["training.pretrain", "--modality", "fundus"], "results/stage1_fundus.json"),
    ("oct", ["training.pretrain", "--modality", "oct"], "results/stage1_oct.json"),
    ("tokens", ["training.extract_tokens"], "datasets/cache/tokens_oct.npz"),
    *(encoder(m, name, backbone) for m in ("fundus", "oct") for name, backbone in (("resnet50", "resnet50.a1_in1k"), ("efficientnet_b3", "efficientnet_b3.ra2_in1k"))),
    ("grid", ["experiments.run_experiments", "--workers", "3"], None),
    ("endtoend", ["experiments.run_experiments", "--groups", "endtoend"], None),
    ("start", ["experiments.run_experiments", "--groups", "start"], None),
    *(scratch(m) for m in ("fundus", "oct")),
    ("views", ["training.anchor"], "datasets/cache/views_oct.npy"),
    ("focus", ["experiments.run_experiments", "--groups", "focus", "--workers", "2"], None),
    ("evidence", ["experiments.evidence_function"], "results/analysis/evidence_function.csv"),
    ("statistics", ["experiments.analyse"], None),
    ("cases", ["experiments.case_study"], None),
    ("explanations", ["explainability.explain"], "results/explainability/faithfulness.csv"),
    ("complexity", ["experiments.measure_complexity"], "results/analysis/complexity.csv"),
    ("tables", ["experiments.make_tables"], None),
    ("figures", ["experiments.make_figures"], None),
    ("diagrams", ["experiments.make_diagrams"], None),
    ("paper", ["experiments.make_paper"], None),
]


def main() -> None:
    names = [name for name, _, _ in STEPS]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", choices=names, help="repeat this step and all later ones; finished runs of the grid stay")
    parser.add_argument("--list", action="store_true", help="show the steps and what is finished; - = always started, skips finished parts itself or is quick")
    args = parser.parse_args()
    first = names.index(args.start) if args.start else len(names)
    for _, _, proof in STEPS[first:] if not args.list else ():  # so that an interrupted repetition goes on where it stopped
        if proof is not None:
            (ROOT / proof).unlink(missing_ok=True)
    for i, (name, command, proof) in enumerate(STEPS):
        done = proof is not None and (ROOT / proof).exists() and i < first
        if args.list or done:
            print(f"[{'-' if proof is None else 'x' if done else ' '}] {name:23s} {' '.join(command)}")
            continue
        if args.start and i < first:
            continue
        print(f"--- {name}", flush=True)
        code = subprocess.run([sys.executable, "-I", str(ROOT / "run.py"), *command]).returncode
        if code:
            raise SystemExit(f"step {name} failed with exit code {code}; fix the cause and start the command again")


if __name__ == "__main__":
    main()
