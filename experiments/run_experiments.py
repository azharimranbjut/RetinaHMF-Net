"""Run the experiment grid of the paper; finished runs are skipped.

    python -I run.py experiments.run_experiments --groups main fusion --seeds 0 1 2 --workers 3
    python -I run.py experiments.run_experiments --list

One fusion run keeps a GPU busy for a fraction of the time only, so several workers
finish the grid much faster than one. If one of them stops, for example after a reset of
the GPU driver, new ones take over its runs.

Every run is a set of overrides on configs/default.yaml, so all methods share the folds, the
stage-1 encoders, the unpaired data, the steps of the joint training and the evaluation code.
The networks of the groups "endtoend" and "start" are the exception: they learn from the pairs alone, most
of them from pixels. The group "focus" trains a small network on pixels before its fusion; it needs training.anchor once.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable

import torch

from training.retina_dataset import RetinaStore, TokenSource
from training.train_multimodal import run, run_folder
from utils.common import get_device
from utils.config import ROOT, apply_overrides, config_from_args

# A comparison method keeps the training patients, the steps of the joint training and all label losses of the full
# model, also those on the answers from one image of a pair. Only the network after the encoders differs. EyeMoSt+ is
# the exception (REPORTED): its label loss scores only the reported classes.
FAIR = {"model.evidential": False, "model.split": False, "loss.kd": 0.0, "loss.quality": 0.0}
PAIRS_ONLY = {"train.unpaired": False}
PAIRS_NO_RELIABILITY = PAIRS_ONLY | {"model.reliability": False}  # few pairs are too few to set patients aside
NO_PAIRING = {"train.pairing": False}                      # same eyes and labels, every image on its own
NO_HSL = PAIRS_ONLY | {"train.partitions": "set"}             # one dataset, its own label classes
NO_PSPL = {"model.split": False, "model.redundancy": "sum"}  # one stream per modality, treated as independent
NO_TCUF = {"model.fusion": "concat"}
NO_MMRD = {"train.subset_training": False}                    # the label of a pair trains the joint answer only
# A conventional network: pairs only, joint answer only, trained from ImageNet weights with the learning rate of stage 1.
CONVENTIONAL = FAIR | NO_HSL | NO_MMRD | {"train.encoder": "finetune", "model.init": "imagenet", "train.lr_encoder": 1.0e-4}
# The same network, but from the encoders of stage 1 instead of ImageNet weights: does this better start explain the advantage
# with few pairs? Planned when all other results were known, but before any result of these runs (docs/retinal_start.md).
RETINAL = CONVENTIONAL | {"model.fusion": "concat", "model.init": "unimodal"}
STARTS = {
    "retinal": RETINAL,                                            # only the start differs from the network "endtoend"
    "retinal_small_rate": RETINAL | {"train.lr_encoder": 1.0e-5},  # a usual rate for the fine-tuning of trained encoders
    "retinal_frozen": RETINAL | {"train.encoder": "frozen"},       # the encoders stay as they are, as in all fusion runs
}
START_FRACTIONS = (0.1, 0.25)  # where the network from ImageNet weights was significantly worse in at least one task
EXTERNAL = {"evaluation.external": True}
SAME_WEIGHTS = {"evaluation.rules": True}                    # other fusion rules on the same trained network
KEEP_WEIGHTS = {"train.save_checkpoint": True}               # read by explainability/explain.py
NO_PAIRS = {"train.paired_fraction": 0.0, "evaluation.calibrate": False}  # no paired label of any kind, not even for a threshold
WHOLE = {"data.wide_field": "whole"}                         # wide-field photographs as they are
LONGER = {"train.steps": 2400}                               # three times the usual joint training


def one_modality(kind: str) -> dict:
    return FAIR | {"model.fusion": "average", "data.modalities": [kind]}


FUSION_RULES = ("concat", "gated", "bilinear", "cross_attention", "transformer", "average", "product", "dempster")
# Published models rebuilt on the same encoders (models/published.py) with all pairs and with those of a tenth of the
# patients. They were added after the results of all other methods were known; their settings were fixed before their own.
FEW = {"train.paired_fraction": 0.1}


REPORTED = {"train.partitions": "decision"}  # EyeMoSt+ knows only the reported classes, so its label loss scores these


def published(*kinds: str) -> dict[str, dict]:
    runs = {f"published_{kind}": FAIR | (REPORTED if kind == "eyemost" else {}) | {"model.fusion": kind} for kind in kinds}
    return runs | {f"{name}_10": overrides | FEW for name, overrides in runs.items()}
FRACTIONS = (0.0, 0.1, 0.25, 0.5)
# Curve label -> (overrides, name of the finished run that is its 100 % point).
CURVES: dict[str, tuple[dict, str]] = {
    "retinahmf": ({}, "retinahmf"),
    "no_pairing": (NO_PAIRING, "efficiency_no_pairing_100"),
    "pairs_only": (PAIRS_ONLY, "efficiency_pairs_only_100"),
    "pairs_no_reliability": (PAIRS_NO_RELIABILITY, "efficiency_pairs_no_reliability_100"),
    "product": (FAIR | {"model.fusion": "product"}, "fusion_product"),
    "concat": (FAIR | {"model.fusion": "concat"}, "fusion_concat"),
    "transformer": (FAIR | {"model.fusion": "transformer"}, "fusion_transformer"),
    "endtoend": (CONVENTIONAL | {"model.fusion": "concat"}, "endtoend_concat"),
}
WITHOUT_ZERO = ("pairs_only", "pairs_no_reliability", "no_pairing", "endtoend")  # no data at all, or the same run as retinahmf at 0 %
FROM_PIXELS = ("endtoend",)  # not in the default grid: every run trains the encoders again and needs the whole GPU


def curve_points(labels: tuple[str, ...]) -> dict[str, dict]:
    """The runs with less than all paired training patients."""
    runs = {}
    for label in labels:
        overrides = CURVES[label][0]
        for fraction in FRACTIONS:
            if fraction == 0 and label in WITHOUT_ZERO:
                continue
            extra = {"train.paired_fraction": fraction} if fraction else NO_PAIRS
            if fraction == 0 and label == "retinahmf":
                extra = extra | EXTERNAL | SAME_WEIGHTS | KEEP_WEIGHTS
            runs[f"efficiency_{label}_{round(100 * fraction)}"] = overrides | extra
    return runs


GROUPS: dict[str, dict[str, dict]] = {
    "main": {"retinahmf": EXTERNAL | SAME_WEIGHTS | KEEP_WEIGHTS},
    "unimodal": {f"unimodal_{m}": one_modality(m) | EXTERNAL for m in ("fundus", "oct")},
    "fusion": {f"fusion_{kind}": FAIR | {"model.fusion": kind} for kind in FUSION_RULES}
    | {f"fusion_{kind}_joint_only": FAIR | NO_MMRD | {"model.fusion": kind} for kind in ("concat", "transformer")},
    "ablation": {
        "ablation_baseline": NO_HSL | NO_PSPL | NO_TCUF | NO_MMRD,  # evidential like all others, so each row adds one component
        "ablation_hsl": NO_PSPL | NO_TCUF | NO_MMRD,
        "ablation_hsl_pspl": NO_TCUF | NO_MMRD,
        "ablation_hsl_pspl_tcuf": NO_MMRD,
        "ablation_no_hsl": NO_HSL,
        "ablation_no_pspl": NO_PSPL,
        "ablation_no_tcuf": NO_TCUF,
    },
    "mechanism": {
        "mechanism_label_set_loss": {"train.partitions": "set"},
        "mechanism_label_resolved_partitions": {"train.partitions": "label"},
        "mechanism_softplus_evidence": {"model.evidence": "softplus"},
        "mechanism_stronger_kl": {"loss.kl": 0.1},
        "mechanism_exact_labels_only": {"train.partitions": "finest"},
        "mechanism_double_counting": {"model.redundancy": "sum"},
        "mechanism_no_conflict": {"model.conflict": "none"},
        "mechanism_evidence_conflict": {"model.conflict": "evidence"},
        "mechanism_no_reliability": {"model.reliability": False},
        "mechanism_reliability_same_patients": {"train.reliability_share": 0.0},  # learned with the evidence, on eyes that the network knows
        "mechanism_no_synergy": {"model.synergy": False},
        "mechanism_no_alignment": {"loss.align": 0.0},
        "mechanism_no_distillation": {"loss.kd": 0.0},
        "mechanism_confidence_weighted_distillation": {"loss.kd_weighting": "confidence"},
    },
    "balancing": {f"balance_{m}": {"train.balance": m} for m in ("uncertainty", "gradnorm", "pcgrad")}
    | {f"single_task_{t}": {"model.tasks": [t]} for t in ("dr", "dme")},
    "efficiency": {
        "efficiency_pairs_only_100": PAIRS_ONLY,
        "efficiency_pairs_no_reliability_100": PAIRS_NO_RELIABILITY,
        "efficiency_no_pairing_100": NO_PAIRING,
        "efficiency_primary_pairs_100": {"train.primary_pairs_only": True},  # no training eye from the block with the shortcut
    } | curve_points(tuple(c for c in CURVES if c not in FROM_PIXELS)),
    "field": {
        "field_whole": WHOLE,
        "field_whole_no_pairs": WHOLE | NO_PAIRS,
        "field_whole_fundus": WHOLE | one_modality("fundus"),
        "field_whole_concat": WHOLE | FAIR | {"model.fusion": "concat"},
    },
    "length": {  # the usual training repeats a paired eye ten times as often as an unpaired image, so more steps may help one method and harm another
        "length_retinahmf": LONGER,
        "length_no_pairs": LONGER | NO_PAIRS,
        "length_concat": LONGER | FAIR | {"model.fusion": "concat"},
        "length_product": LONGER | FAIR | {"model.fusion": "product"},
        "length_fundus": LONGER | one_modality("fundus"),
        "length_oct": LONGER | one_modality("oct"),
    },
    "published": published("eyemost", "imdr", "edrl"),
    "focus": published("focus"),
    # Rows of a table without tests: EyeMoSt+ trained longer, with the ranking loss of its released code and without this loss, IMDR
    # without the bound whose weight its paper leaves open, and EDRL without the divergence that its released code switches off.
    "published_check": {
        "check_eyemost_longer": LONGER | FAIR | REPORTED | {"model.fusion": "eyemost"},
        "check_eyemost_summed": FAIR | REPORTED | {"model.fusion": "eyemost_summed_ranking"},
        "check_eyemost_summed_longer": LONGER | FAIR | REPORTED | {"model.fusion": "eyemost_summed_ranking"},
        "check_eyemost_no_ranking": FAIR | REPORTED | {"model.fusion": "eyemost_no_ranking"},
        "check_imdr_no_bound": FAIR | {"model.fusion": "imdr_no_bound"},
        "check_edrl_no_js": FAIR | {"model.fusion": "edrl_no_js"},
    },
    "endtoend": {
        "endtoend_concat": CONVENTIONAL | {"model.fusion": "concat"},
        "endtoend_early": CONVENTIONAL | {"model.fusion": "early"},  # channel stacking needs both images of an eye
    } | curve_points(FROM_PIXELS),
    "start": {f"start_{label}_{round(100 * f)}": overrides | {"train.paired_fraction": f}
              for f in START_FRACTIONS for label, overrides in STARTS.items()},
}


def finished(cfg: dict, name: str, seed: int, fold: int) -> bool:
    return (run_folder(apply_overrides(cfg, {"seed": seed, "data.fold": fold}), name) / "training.json").exists()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="*", default=[g for g in GROUPS if g not in ("endtoend", "start", "focus")], choices=list(GROUPS))
    parser.add_argument("--only", nargs="*", help="run names; overrides --groups")
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--minutes", type=float, default=float("inf"), help="do not start new runs after this time")
    parser.add_argument("--workers", type=int, default=1, help="processes that share the grid")
    parser.add_argument("--jobs-from-stdin", action="store_true", help=argparse.SUPPRESS)  # how the processes get their part
    parser.add_argument("--list", action="store_true", help="show the grid and what is finished")
    args, cfg = config_from_args(parser)
    every = {name: overrides for group in GROUPS.values() for name, overrides in group.items()}
    names = args.only or [name for group in args.groups for name in GROUPS[group]]
    unknown = set(names) - set(every)
    if unknown:
        parser.error(f"unknown runs: {sorted(unknown)}")
    folds = range(cfg["data"]["folds"])
    if args.list:
        for name in names:
            state = " ".join("".join("x" if finished(cfg, name, s, f) else "." for f in folds) for s in args.seeds)
            print(f"[{state}] {name}: {every[name]}")
        return
    # Seeds are the outer loop: an interrupted grid still holds complete comparisons.
    jobs, until = [(n, s, f) for s in args.seeds for n in names for f in folds], time.time() + 60 * args.minutes
    missing = lambda: [job for job in jobs if not finished(cfg, *job)]
    if args.jobs_from_stdin:
        work = json.load(sys.stdin)
        run_jobs(cfg, every, work["jobs"], work["until"])
    elif args.workers > 1:
        command = [sys.executable, "-I", str(ROOT / "run.py"), "experiments.run_experiments", *sys.argv[1:], "--jobs-from-stdin"]
        left = share(command, missing, args.workers, until)
        if left and time.time() < until:
            raise SystemExit(f"{len(left)} runs are missing, for example {left[:5]}")
    else:
        run_jobs(cfg, every, missing(), until)


def share(command: list[str], missing: Callable[[], list], workers: int, until: float, pause: float = 20.0) -> list:
    """Give the missing runs to several processes and return those that nobody could finish.

    The result files decide what is missing, not the exit codes. New processes get what a stopped
    one has left over, as long as every round finishes at least one run.
    """
    left, before = missing(), None
    while left and len(left) != before and time.time() < until:
        if before is not None:
            print(f"{len(left)} runs are left, starting new workers", flush=True)
            time.sleep(pause)  # the driver needs a moment after a reset
        processes = []
        for i in range(min(workers, len(left))):
            with tempfile.TemporaryFile("w+") as part:
                json.dump({"jobs": left[i::workers], "until": until}, part)
                part.seek(0)
                processes.append(subprocess.Popen(command, stdin=part))
        for process in processes:
            process.wait()
        left, before = missing(), len(left)
    return left


def gpu_answers() -> bool:
    """False after a reset of the driver: the process has to be started again before it can use the GPU."""
    try:
        return torch.ones(2, device=get_device()).sum().item() == 2
    except RuntimeError:
        return False


def run_jobs(cfg: dict, every: dict[str, dict], jobs: list, until: float) -> None:
    """Train and test one (name, seed, fold) after the other in this process."""
    store, tokens, failed, started = RetinaStore(cfg), None, [], time.time()
    if any(every[n].get("train.encoder", cfg["train"]["encoder"]) == "frozen" for n, _, _ in jobs):
        tokens = TokenSource(cfg, get_device())
    print(f"{len(jobs)} runs to do", flush=True)
    for i, (name, seed, fold) in enumerate(jobs, 1):
        if time.time() > until:
            print(f"time budget reached, {len(jobs) - i + 1} runs left")
            break
        print(f"--- {i}/{len(jobs)} after {(time.time() - started) / 60:.1f} min: ", end="", flush=True)
        run_cfg = apply_overrides(copy.deepcopy(cfg), {**every[name], "seed": seed, "data.fold": fold})
        try:
            run(run_cfg, name, store, tokens, log=_last_line_only)
        except Exception:  # one broken configuration must not stop an overnight grid
            traceback.print_exc()
            failed.append(f"{name} seed {seed} fold {fold}")
            print(f"FAILED {failed[-1]}", flush=True)
            if not gpu_answers():
                raise SystemExit("the GPU does not answer any more; start the grid again, finished runs are kept")
        gc.collect()
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"{len(failed)} runs failed: {failed}")


def _last_line_only(text: str) -> None:
    if text.startswith("["):
        print(text, flush=True)


if __name__ == "__main__":
    main()
