"""Statistics of all finished runs, in two long tables that the paper tables and figures read.

    python -I run.py experiments.analyse

results/analysis/metrics.csv      one line per run, test set, condition, population, task and metric:
                                  mean over the trained models, their SD, patient-level bootstrap 95 % CI
results/analysis/comparisons.csv  paired differences between two runs on the same patients, with Holm
                                  correction inside each family of comparisons
results/analysis/tests.csv        DeLong and McNemar tests on one eye per patient (main comparisons only)
results/analysis/reliability.csv  does the reliability of a modality rank its errors on paired eyes?
results/analysis/discount.csv     what the discount by the reliability does to the answers from one image
results/analysis/ood.csv          uncertainty on images outside the scope of the model
results/analysis/evidence.csv     share of the fused evidence that comes from each source
results/analysis/encoders.csv     the encoders of stage 1 on the test sets with one modality
results/analysis/choices.csv      the headline numbers under other decisions of the analysis

Two conditions change the use of the complete answer and not the images. With "level_cuts" the DR level
comes from two cuts on the expected level, which the validation eyes of each fold set as they set the DME
threshold. With "uncalibrated" ECE and NLL judge the probabilities before the calibration. The condition
"gain" exists in comparisons.csv only: such a row compares what the longer training adds to two networks.

Populations: "primary" is the block of the paired set that mixes healthy and diseased eyes (see
preprocessing/audit_shortcuts.py), "diabetic" its eyes with DR, "wide" its eyes with wide-field
photographs, whose camera says nothing about the diagnosis, and "all" the whole set.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from evaluation.metrics import binary_auroc, quadratic_kappa
from evaluation.results import METRICS, Predictions, before_calibration, compare, compare_gains, evaluated_classes, finished_seeds, load, per_model, record_groups, summarise
from evaluation.statistical_analysis import PAIRED_REPLICATES, bootstrap_ci, delong_test, holm, mcnemar_test, one_per_patient
from experiments.late_fusion import SOURCES, WEIGHTS
from experiments.late_fusion import main as late_fusion
from experiments.run_experiments import CURVES, FRACTIONS, GROUPS, START_FRACTIONS, STARTS
from losses.label_space import SPACES, VIEWS, aggregate, view_label
from models.uncertainty_fusion import RULES
from utils.config import config_from_args, resolve

FULL = "retinahmf"
UNPAIRED_ONLY = "efficiency_retinahmf_0"
SAME_PATIENTS = "mechanism_reliability_same_patients"
CONVENTIONAL = ("endtoend_early", "endtoend_concat")  # trained on the pairs alone, from ImageNet weights
PRIMARY = {"dr": "qwk", "dme": "auroc"}
SECONDARY = {"dr": ("auroc", "macro_f1", "nll"), "dme": ("auprc", "macro_f1", "nll")}
ORDINAL_ONLY, BINARY_ONLY = {"qwk"}, {"sensitivity", "specificity"}
DECISION_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "qwk")  # all others do not change with the cuts
EXTERNAL_METRICS = ("qwk", "auroc", "balanced_accuracy", "macro_f1", "ece")
PUBLISHED = tuple(n for group in ("published", "focus") for n in GROUPS[group] if not n.endswith("_10"))  # models/published.py
PUBLISHED_CHECKS = tuple(GROUPS["published_check"])  # other versions of three published models; rows of a table, never tested
ROBUSTNESS = (FULL, UNPAIRED_ONLY, "ablation_hsl_pspl_tcuf", "mechanism_no_distillation", "fusion_concat", "fusion_concat_joint_only", "fusion_transformer",
              "fusion_product", "fusion_fixed_weight", *PUBLISHED, *SOURCES)
FEW_PUBLISHED = ("efficiency_retinahmf_10", "efficiency_concat_10", *(f"{n}_10" for n in PUBLISHED))  # with a tenth of the paired patients
CHOICES = (FULL, UNPAIRED_ONLY, *GROUPS["fusion"], *PUBLISHED, *CONVENTIONAL, *WEIGHTS, *SOURCES, *FEW_PUBLISHED, *PUBLISHED_CHECKS)
# Without paired eyes no OCT image has a DR grade, so that the DR answer is that of the photograph whatever the fusion does.
DME_ONLY = ("fusion rule, no paired eyes", "one image, no paired eyes")
LEVEL_CUTS, UNCALIBRATED, GAIN = "level_cuts", "uncalibrated", "gain"
DR_ONLY = ("DR cuts, no paired eyes", "DR cuts, other fusion methods")
ON_THE_CURVES = tuple(dict.fromkeys(n for c, (_, full) in CURVES.items() for n in (*(f"efficiency_{c}_{round(100 * f)}" for f in FRACTIONS), full)))
FIELD_PAIRS = {  # runs with the central part of the wide-field photographs and their twins with the whole photographs
    FULL: "field_whole", UNPAIRED_ONLY: "field_whole_no_pairs", "fusion_concat": "field_whole_concat", "unimodal_fundus": "field_whole_fundus",
}
LENGTH_PAIRS = {  # runs with three times the steps of the joint training and their twins with the usual number
    "length_retinahmf": FULL, "length_no_pairs": UNPAIRED_ONLY, "length_concat": "fusion_concat", "length_product": "fusion_product",
    "length_fundus": "unimodal_fundus", "length_oct": "unimodal_oct",
}
CONDITIONS = ("missing_oct", "missing_fundus", *(f"degraded_{m}_{k}" for k in ("seen", "unseen") for m in ("fundus", "oct", "both")))
# Comparisons with missing or degraded images: family, condition and the two methods. They were added after the values of the methods were known.
SITUATION_PAIRS = [(f"fusion methods, {c}", c, FULL, n) for c in ("missing_oct", "missing_fundus", "degraded_both_seen", "degraded_both_unseen")
                   for n in ROBUSTNESS if n.startswith("fusion_")]
SITUATION_PAIRS += [("training with single images", c, a, b) for a, b in ((FULL, "ablation_hsl_pspl_tcuf"), ("fusion_concat", "fusion_concat_joint_only"))
                    for c in ("missing_oct", "missing_fundus")]
SITUATION_PAIRS += [("two parts of MMRD", c, a, b) for a, b in ((FULL, "mechanism_no_distillation"), ("mechanism_no_distillation", "ablation_hsl_pspl_tcuf"))
                    for c in ("missing_oct", "missing_fundus")]  # the distillation and the labels of the answers from single images
# The same share of the paired training patients with and without the unpaired images in stage 3, also added when values were known.
UNPAIRED_IMAGES = [(FULL if f == 1 else f"efficiency_retinahmf_{round(100 * f)}", f"efficiency_{c}_{round(100 * f)}")
                   for c in ("pairs_only", "pairs_no_reliability") for f in (*FRACTIONS[1:], 1.0)]
# A conventional network with a part of the pairs against training without pairs and against the same pairs with the unpaired images.
# Planned after the first results of this network with all pairs, before any result with fewer pairs.
FEW_PAIRS = [(UNPAIRED_ONLY, f"efficiency_endtoend_{round(100 * f)}") for f in FRACTIONS[1:]]
FEW_PAIRS += [(f"efficiency_retinahmf_{round(100 * f)}", f"efficiency_endtoend_{round(100 * f)}") for f in FRACTIONS[1:]]
# The conventional network from the encoders of stage 1 instead of ImageNet weights: against RetinaHMF-Net with the same patients, and
# against its own start from ImageNet weights. Fixed when all other results were known, before these runs were started (docs/retinal_start.md).
START, EFFECT_OF_START = "start from the retinal encoders", "effect of the start"
START_PAIRS = [(START, f"efficiency_retinahmf_{round(100 * f)}", f"start_{label}_{round(100 * f)}") for f in START_FRACTIONS for label in STARTS]
START_PAIRS += [(EFFECT_OF_START, f"start_retinal_{round(100 * f)}", f"efficiency_endtoend_{round(100 * f)}") for f in START_FRACTIONS]
# Three groups that a review of the first complete results asked for, so all of their values were known before.
OTHER_FUSIONS = ("product", "concat", "transformer")  # with a curve of their own
FEWER_PAIRS = [(f"efficiency_retinahmf_{s}", f"efficiency_{c}_{s}") for s in (0, 10, 25, 50) for c in OTHER_FUSIONS]
GAIN_OF_PAIRS = [(CURVES[c][1] if s == 100 else f"efficiency_{c}_{s}", f"efficiency_{c}_0") for c in ("retinahmf", *OTHER_FUSIONS) for s in (10, 25, 50, 100)]
LONGER_NO_PAIRS = [("length_no_pairs", "length_retinahmf"), ("length_no_pairs", FULL)]
# The published models came last, when all other results were known. These families were fixed before any of their test
# results was read, and so were the settings of each model before its own results (docs/published_models.md). The first
# family is the main one, the others are exploratory. They are families of their own, so that no earlier p-value changes.
PUBLISHED_PAIRS = [("published models", "complete", FULL, n) for n in PUBLISHED]
PUBLISHED_PAIRS += [("published models, few pairs", "complete", "efficiency_retinahmf_10", f"{n}_10") for n in PUBLISHED]
PUBLISHED_PAIRS += [("published models against concatenation", "complete", "fusion_concat", n) for n in PUBLISHED]
PUBLISHED_PAIRS += [(f"published models, {c}", c, FULL, n) for c in ("missing_oct", "missing_fundus", "degraded_both_seen", "degraded_both_unseen") for n in PUBLISHED]
BETTER_IMAGE = {"dr": "unimodal_fundus", "dme": "unimodal_oct"}  # known from the other results; its family is "published models against one image"
JOINT = ("fusion", "published models")  # both compare the full model with other fusions, so they are also corrected together
OTHER_TRAINING = (FULL, "efficiency_pairs_only_100", *CONVENTIONAL, *SOURCES)  # what the training without paired eyes is compared with
CALIBRATION_RUNS = (*SOURCES, *WEIGHTS, *GROUPS["fusion"], *PUBLISHED, *CONVENTIONAL, FULL, UNPAIRED_ONLY, *(f"efficiency_{c}_0" for c in OTHER_FUSIONS))


def metric_names(classes: int, ordinal: bool) -> list[str]:
    skip = (set() if ordinal else ORDINAL_ONLY) | (set() if classes == 2 else BINARY_ONLY)
    return [m for m in METRICS if m not in skip]


def diabetic(cfg: dict, name: str, pred: Predictions) -> Predictions:
    """Eyes with diabetic retinopathy: DME against no DME can then not be solved by detecting DR."""
    dr = load(cfg, name, "dr")
    return pred.subset(np.isin(pred.rows, dr.rows[dr.y >= 1])) if dr is not None else pred.subset(np.zeros(len(pred.y), bool))


def restrict(cfg: dict, name: str, pred: Predictions, population: str) -> Predictions:
    if population == "diabetic":
        return diabetic(cfg, name, pred)
    return pred.subset((record_groups(cfg)["field"] == "wide").to_numpy()[pred.rows]) if population == "wide" else pred


def best_cuts(level: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The two cuts on the expected DR level with the highest QWK.

    If several pairs are equally good, their mean is taken. This rule was fixed before the results,
    and the QWK of the mean can lie slightly below the highest one.
    """
    values = np.unique(level)
    middle = (values[1:] + values[:-1]) / 2
    pairs = np.array([(a, b) for i, a in enumerate(middle) for b in middle[i:]])
    qwk = np.array([quadratic_kappa((level > a).astype(int) + (level > b), y, 3) for a, b in pairs])
    return pairs[qwk > np.nanmax(qwk) - 1e-9].mean(0)


def with_level_cuts(cfg: dict, name: str, pred: Predictions) -> Predictions:
    """The same DR probabilities, but the level is the expected one after the cuts of the fold that tested the eye."""
    view, decision = VIEWS[cfg["evaluation"]["paired_views"]["dr"]], np.full_like(pred.decision, -1)
    for i, seed in enumerate(finished_seeds(cfg, name)):
        for fold in range(cfg["data"]["folds"]):
            folder = resolve(cfg["paths"]["results"]) / name / f"seed{seed}" / f"fold{fold}"
            with np.load(folder / "validation__complete.npz") as validation, np.load(folder / "paired__complete.npz") as test:
                y, here = validation["dr_y"], np.isin(pred.rows, test["rows"])
                low, high = best_cuts(before_calibration(validation, "dr", view)[y >= 0] @ np.arange(3), y[y >= 0])
            level = pred.raw[here, i] @ np.arange(3)
            decision[here, i] = (level > low).astype(int) + (level > high)
    return replace(pred, decision=decision)


def answers(cfg: dict, name: str, task: str, set_name: str, condition: str, primary: bool = True) -> Predictions | None:
    other_use = condition in (LEVEL_CUTS, UNCALIBRATED)
    pred = load(cfg, name, task, set_name, "complete" if other_use else condition, primary=primary)
    if pred is None or not other_use:
        return pred
    return with_level_cuts(cfg, name, pred) if condition == LEVEL_CUTS else replace(pred, prob=pred.raw)


def describe(job: tuple) -> list[dict]:
    """Metrics of one run in one situation; ``wanted`` limits them to those that a table shows."""
    cfg, name, task, set_name, condition, population, wanted, replicates = job
    pred = answers(cfg, name, task, set_name, condition, primary=population != "all")
    if pred is None:
        return []
    pred = restrict(cfg, name, pred, population).labelled()
    if len(np.unique(pred.y)) < 2:
        return []
    k = pred.prob.shape[2]
    names = [m for m in metric_names(k, ordinal=task == "dr" and k > 2) if not wanted or m in wanted]
    head = {"run": name, "set": set_name, "condition": condition, "population": population, "task": task}
    size = {"n": len(pred.y), "patients": len(np.unique(pred.patient)), "models": pred.prob.shape[1]}
    return [head | {"metric": m} | v | size for m, v in summarise(pred, names, replicates).items()]


def contrast(job: tuple) -> list[dict]:
    """Differences a - b for the primary and secondary metrics of one task; positive means a is better."""
    cfg, family, a, b, task, population, replicates = job
    (name_a, condition_a), (name_b, condition_b) = a, b
    first, second = (answers(cfg, n, task, "paired", c) for n, c in (a, b))
    if first is None or second is None:
        return []
    first, second = restrict(cfg, name_a, first, population), restrict(cfg, name_b, second, population)
    head = {"family": family, "a": name_a, "condition_a": condition_a, "b": name_b, "condition_b": condition_b, "task": task}
    metrics = (PRIMARY[task], *SECONDARY[task])
    if LEVEL_CUTS in (condition_a, condition_b):
        metrics = [m for m in metrics if m in DECISION_METRICS]
    elif UNCALIBRATED in (condition_a, condition_b):
        metrics = ["nll"]
    return [head | {"metric": m, "primary": m == PRIMARY[task]} | v for m, v in compare(first, second, metrics, replicates).items()]


def gains_by_length(cfg: dict, replicates: int) -> list[dict]:
    """What the longer training adds without paired training eyes, minus what it adds with all of them.

    This is also by how much the longer training makes the loss without these eyes smaller. The question came
    up when both losses were known, so these rows belong to no family and get no adjusted p-value.
    """
    (a, b), rows = LONGER_NO_PAIRS[0], []
    for task in PRIMARY:
        four = [load(cfg, n, task) for n in (LENGTH_PAIRS[a], a, LENGTH_PAIRS[b], b)]
        if any(p is None for p in four) or len({p.raw.shape for p in four}) > 1:  # missing runs or seeds
            continue
        head = {"family": "gain by longer training", "a": a, "condition_a": GAIN, "b": b, "condition_b": GAIN, "task": task, "primary": False}
        rows += [head | {"metric": m} | v for m, v in compare_gains(four[:2], four[2:], (PRIMARY[task], "nll"), replicates).items()]
    return rows


def comparison_jobs(cfg: dict, available: set[str], replicates: int) -> list[tuple]:
    """Holm's correction acts inside each family and task on the primary metric.

    The families were fixed in advance, except DR_ONLY, "before the calibration" and those of SITUATION_PAIRS,
    UNPAIRED_IMAGES, FEW_PAIRS, START_PAIRS, FEWER_PAIRS, GAIN_OF_PAIRS, LONGER_NO_PAIRS and PUBLISHED_PAIRS, see the comments above.
    FIELD_PAIRS, "wide-field eyes" and two rows of the group "mechanism" (softplus evidence, reliability on the
    same patients) were planned after first results of earlier versions, but before the final runs.
    """
    plain = lambda name: (name, "complete")
    fusion = [*GROUPS["fusion"], *CONVENTIONAL, *WEIGHTS]
    pairs = [("modality", plain(FULL), plain(s)) for s in SOURCES]
    pairs += [("fusion", plain(FULL), plain(n)) for n in fusion]
    for group in ("ablation", "mechanism", "balancing"):
        pairs += [(group, plain(FULL), plain(n)) for n in GROUPS[group]]
    pairs += [("fusion rule, same weights", plain(FULL), (FULL, f"rule_{r}")) for r in RULES]
    pairs += [("fusion rule, no paired eyes", plain(UNPAIRED_ONLY), (UNPAIRED_ONLY, f"rule_{r}")) for r in RULES]
    pairs += [("one image, no paired eyes", plain(UNPAIRED_ONLY), (UNPAIRED_ONLY, c)) for c in ("missing_oct", "missing_fundus")]
    pairs += [("unpaired against paired training", plain(UNPAIRED_ONLY), plain(n)) for n in OTHER_TRAINING]
    pairs += [("before the calibration", (UNPAIRED_ONLY, UNCALIBRATED), (n, UNCALIBRATED)) for n in OTHER_TRAINING]
    pairs += [(DR_ONLY[0], (UNPAIRED_ONLY, LEVEL_CUTS), b) for b in (plain(FULL), (FULL, LEVEL_CUTS), plain(UNPAIRED_ONLY))]
    pairs += [(DR_ONLY[1], (f"efficiency_{c}_0", LEVEL_CUTS), plain(CURVES[c][1])) for c in OTHER_FUSIONS]
    pairs += [("which pairs matter", plain(FULL), plain(n)) for n in ("efficiency_no_pairing_100", "efficiency_primary_pairs_100")]
    pairs += [(family, (a, c), (b, c)) for family, c, a, b in (*SITUATION_PAIRS, *PUBLISHED_PAIRS)]
    pairs += [("unpaired images in stage 3", plain(a), plain(b)) for a, b in UNPAIRED_IMAGES]
    pairs += [("end-to-end training on few pairs", plain(a), plain(b)) for a, b in FEW_PAIRS]
    pairs += [(family, plain(a), plain(b)) for family, a, b in START_PAIRS]
    pairs += [("fusion methods, fewer pairs", plain(a), plain(b)) for a, b in FEWER_PAIRS]
    pairs += [("gain of the pairs", plain(a), plain(b)) for a, b in GAIN_OF_PAIRS]
    pairs += [("longer training without pairs", plain(a), plain(b)) for a, b in LONGER_NO_PAIRS]
    pairs += [(family, plain(a), plain(b)) for family, twins in (("field match", FIELD_PAIRS), ("training length", LENGTH_PAIRS)) for a, b in twins.items()]
    jobs = [(cfg, *pair, task, "primary", replicates) for pair in pairs for task in PRIMARY if pair[0] not in (DR_ONLY if task == "dme" else DME_ONLY)]
    jobs += [(cfg, "modality, eyes with DR", plain(FULL), plain(s), "dme", "diabetic", replicates) for s in SOURCES]
    jobs += [(cfg, "wide-field eyes", plain(a), plain(b), task, "wide", replicates)
             for a, b in (*((FULL, s) for s in SOURCES), (UNPAIRED_ONLY, FULL)) for task in PRIMARY]
    jobs += [(cfg, "published models against one image", plain(BETTER_IMAGE[task]), plain(n), task, "primary", replicates) for n in PUBLISHED for task in PRIMARY]
    return [job for job in jobs if {job[2][0], job[3][0]} <= available]


def only_complete_families(jobs: list[tuple], seeds: dict[str, list[int]]) -> list[tuple]:
    """Holm's correction counts all runs of these families, so none of them is tested before each has the seeds of the full model."""
    for runs, families, words in (("published_", "published models", "the published models"), ("start_", (START, EFFECT_OF_START), "the networks from the retinal encoders")):
        waiting = [n for n in seeds if n.startswith(runs) and seeds[n] != seeds[FULL]]
        if waiting:
            print(f"No tests with {words} yet, these runs are not finished: {', '.join(waiting)}")
            jobs = [job for job in jobs if not job[1].startswith(families)]
    return jobs


def correct(table: pd.DataFrame) -> pd.DataFrame:
    """Holm's correction inside each family and task, and as a check over the two families of JOINT together."""
    table["p_holm"], table["p_joint"] = np.nan, np.nan
    primary = table[table["primary"]]
    for column, part, keys in (("p_holm", primary, ["family", "task"]), ("p_joint", primary[primary["family"].isin(JOINT)], "task")):
        for _, rows in part.groupby(keys).groups.items():
            table.loc[rows, column] = holm(table.loc[rows, "p"].tolist())
    return table


def classical_tests(cfg: dict, available: set[str]) -> pd.DataFrame:
    """DeLong (DME) and McNemar (DR) need independent cases, so one random eye per patient is used."""
    rows = []
    for other in (*SOURCES, *WEIGHTS, "fusion_concat", UNPAIRED_ONLY):
        if other not in available or FULL not in available:
            continue
        for task in PRIMARY:
            a, b = load(cfg, FULL, task), load(cfg, other, task)
            if a is None or b is None:
                continue
            a, b = a.labelled(), b.labelled()
            one = one_per_patient(a.patient)
            p, q, y = a.ensemble()[one], b.ensemble()[one], a.y[one]
            if task == "dme":
                rows.append({"b": other, "task": task, "test": "DeLong", "n": len(one)} | delong_test(p[:, 1], q[:, 1], y))
            else:
                rows.append({"b": other, "task": task, "test": "McNemar", "n": len(one)} | mcnemar_test(p.argmax(1) == y, q.argmax(1) == y))
    return pd.DataFrame(rows)


def auroc_of_seeds(score: np.ndarray, positive: np.ndarray) -> np.ndarray:
    """AUROC of every network, one per column of the scores. The networks may be wrong about different eyes."""
    positive = np.broadcast_to(positive.reshape(len(score), -1), score.shape) > 0
    return np.array([binary_auroc(score[:, i], positive[:, i]) for i in range(score.shape[1])])


def reliability_transfer(cfg: dict, name: str, replicates: int) -> list[dict]:
    """AUROC with which a low reliability finds the wrong predictions of each single modality.

    The reliability of a run without paired eyes was learned from unpaired images only, so this
    asks whether it carries over to eyes with both images. 1 - max p is the simple alternative,
    and the last cue is the difference of both values on the same replicates.
    """
    out = []
    cues = {"reliability": lambda v: auroc_of_seeds(v[:, :, 0], v[:, :, 2]), "confidence": lambda v: auroc_of_seeds(v[:, :, 1], v[:, :, 2])}
    cues["confidence minus reliability"] = lambda v: cues["confidence"](v) - cues["reliability"](v)
    for task in PRIMARY:
        both = load(cfg, name, task)
        if both is None or "reliability" not in both.extra:
            continue
        for m, (modality, condition) in enumerate((("fundus", "missing_oct"), ("oct", "missing_fundus"))):
            alone = load(cfg, name, task, condition=condition)
            if alone is None:
                continue
            known = both.y >= 0
            answer = alone.raw[known]
            if np.ptp(answer, axis=0).max() < 1e-6:
                continue  # this modality never had a label for the task and gives every eye the same empty answer
            wrong = answer.argmax(2) != both.y[known][:, None]
            trust = both.extra["reliability"][known][:, :, m]
            x = np.stack([-trust, 1 - answer.max(2), wrong], 2)
            for cue, seeds in cues.items():
                if not np.isfinite(seeds(x)).any():
                    continue
                value = bootstrap_ci(x, both.y[known], both.patient[known], lambda v, _: float(np.nanmean(seeds(v))), replicates)
                out.append({"run": name, "task": task, "modality": modality, "cue": cue, "error_rate": float(wrong.mean()),
                            "mean_reliability": float(trust.mean())} | value | {"sd": float(np.nanstd(seeds(x), ddof=1)) if x.shape[1] > 1 else np.nan})
    return out


def without_discount(prob: np.ndarray, trust: np.ndarray, uniform: np.ndarray) -> np.ndarray:
    """Undo D_trust of models/uncertainty_fusion.py, which turns a probability p into trust * p + (1 - trust) * uniform."""
    return (prob - (1.0 - trust) * uniform) / trust


def discount_effect(cfg: dict, name: str, replicates: int) -> list[dict]:
    """NLL before the calibration of the answers from one image, with and without the discount by the learned reliability.

    With two images the reliability also weighs one against the other, which these answers cannot show.
    """
    e, rows = cfg["evaluation"], []
    single = [(s["name"], "complete", s["role"], s["views"]) for s in e["external_sets"] if s["split"] != "ood"]
    single += [("paired", c, kind, e["paired_views"]) for c, kind in (("missing_oct", "fundus"), ("missing_fundus", "oct"))]
    for set_name, condition, kind, views in single:
        for task in views:
            pred = load(cfg, name, task, set_name, condition, primary=set_name == "paired")
            if pred is None or "reliability" not in pred.extra:
                continue
            pred, classes = pred.labelled(), SPACES[task].num_classes
            trust = pred.extra["reliability"][:, :, [0 if kind == "fundus" else 1]].astype(np.float64)
            if not trust.all():  # this modality never saw a label of the task, so it gives no evidence at all
                continue
            uniform = aggregate(np.full((1, classes), 1.0 / classes), evaluated_classes(cfg, task, set_name))[0]
            loss = [-np.log(np.clip(p[np.arange(len(pred.y)), :, pred.y], 1e-12, 1.0)).mean(1) for p in (pred.raw, without_discount(pred.raw, trust, uniform))]
            gain = bootstrap_ci(loss[1] - loss[0], pred.y, pred.patient, lambda v, _: float(v.mean()), replicates)
            rows.append({"run": name, "dataset": set_name, "modality": kind, "task": task, "n": len(pred.y), "mean_reliability": float(trust.mean()),
                         "nll_with": float(loss[0].mean()), "nll_without": float(loss[1].mean())} | gain)
    return rows


def out_of_scope(cfg: dict, name: str, replicates: int) -> list[dict]:
    """Uncertainty before the calibration on images that the model cannot label, against test images of the same dataset.

    The last cue of a network with both modalities is the advantage of the network that knows only the modality of
    these images, whose uncertainty is the entropy of its answer, on the same replicates.
    """
    rows = []
    for m, (task, inside, outside, what) in enumerate((
        ("dr", "ddr", "ddr_ungradable", "ungradable fundus photographs"),
        ("dme", "octdl", "octdl_other", "OCT scans of other retinal diseases"),
    )):
        sets, single = ([load(cfg, n, task, s, primary=False) for s in (inside, outside)] for n in (name, SOURCES[m]))
        if any(s is None for s in sets):
            continue
        joined = lambda pair, doubt: np.concatenate([doubt(p) for p in pair])
        entropy = lambda pair: joined(pair, lambda p: p.extra["raw_uncertainty"])
        far, patient = joined(sets, lambda p: np.full(len(p.y), p is sets[1])), joined(sets, lambda p: p.patient)
        cues = {"uncertainty": (entropy(sets)[:, :, None], lambda v, y: auroc_of_seeds(v[:, :, 0], y))}
        if "quality" in sets[0].extra:
            cues["predicted quality"] = (joined(sets, lambda p: -p.extra["quality"][:, :, m])[:, :, None], cues["uncertainty"][1])
        if name not in SOURCES and all(s is not None for s in single) and single[0].raw.shape[1] == sets[0].raw.shape[1]:  # missing runs or seeds
            if any(not np.array_equal(a.rows, b.rows) for a, b in zip(sets, single)):
                raise ValueError("both networks must be tested on the same images")
            cues["single-modality entropy minus uncertainty"] = (np.stack([entropy(single), entropy(sets)], 2), lambda v, y: auroc_of_seeds(v[:, :, 0], y) - auroc_of_seeds(v[:, :, 1], y))
        for cue, (x, score) in cues.items():
            value = bootstrap_ci(x, far, patient, lambda v, y: float(score(v, y).mean()), replicates)
            seeds = score(x, far).reshape(-1, sets[0].models_per_seed).mean(1)
            rows.append({"run": name, "outside": what, "cue": cue, "n_inside": int((~far).sum()), "n_outside": int(far.sum())} | value
                        | {"sd": float(seeds.std(ddof=1)) if len(seeds) > 1 else np.nan})
    return rows


def evidence_shares(cfg: dict, name: str) -> list[dict]:
    """Mean share of the evidence that only fundus, only OCT, both, or their combination provides, per reference class."""
    rows = []
    for task, classes in (("dr", ("no DR", "NPDR", "PDR")), ("dme", ("no DME", "DME"))):
        pred = load(cfg, name, task)
        if pred is None or "contributions" not in pred.extra:
            continue
        mass = pred.extra["contributions"]
        share = (mass / np.maximum(mass.sum(2, keepdims=True), 1e-9)).mean(1)
        for c, label in enumerate(classes):
            inside = pred.y == c
            if inside.any():
                rows.append({"run": name, "task": task, "reference": label, "n": int(inside.sum()), "mean_conflict": float(pred.extra["conflict"][inside].mean()),
                             **dict(zip(("fundus_only", "oct_only", "shared", "synergy"), share[inside].mean(0).tolist()))})
    return rows


def analysis_choices(cfg: dict, name: str) -> list[dict]:
    """The same predictions judged under other decisions of the analysis, NaN where a decision does not concern the metric."""
    rows, folds = [], record_groups(cfg)["fold"].to_numpy()
    for task, metric in ((*PRIMARY.items(), ("dme", "macro_f1"))):
        pred = load(cfg, name, task)
        if pred is None:
            continue
        pred = pred.labelled()
        score = lambda p, calibrated=False: float(np.mean(per_model(METRICS[metric], p.packed(calibrated), p.y)))
        row = {"run": name, "task": task, "metric": metric, "as_reported": score(pred), "calibrated": np.nan, "most_likely_class": np.nan, LEVEL_CUTS: np.nan}
        if metric == "macro_f1":
            row["most_likely_class"] = score(replace(pred, decision=pred.raw.argmax(2)))
        else:
            row["calibrated"] = score(replace(pred, decision=pred.prob.argmax(2)), calibrated=True)
        if task == "dr":
            row[LEVEL_CUTS] = score(with_level_cuts(cfg, name, pred))
        fold = folds[pred.rows]
        row["mean_of_folds"] = float(np.mean([score(pred.subset(fold == f)) for f in np.unique(fold)]))
        row["wide_field_eyes"] = score(restrict(cfg, name, pred, "wide"))
        rows.append(row)
    return rows


def encoder_tests(cfg: dict, replicates: int) -> list[dict]:
    """The classifiers of training/pretrain.py that start from ImageNet weights, limited to the images of the present manifest.

    Stage 1 reads one B-scan, so the volumes of the Duke set are left out.
    """
    table = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False)
    listed = table.loc[table["split"].isin(("test", "external")), ["fundus_path", "oct_paths"]].agg("".join, axis=1)
    rows = []
    for path in sorted(resolve(cfg["paths"]["results"]).parent.glob("stage1_*.npz")):
        if path.stem.endswith("_scratch"):  # a part of FOCUS, trained from random weights
            continue
        backbone = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["backbone"]
        with np.load(path) as file:
            data = dict(file)
        image = np.char.add(data["fundus_path"], data["oct_paths"])
        known = np.isin(image, listed.to_numpy(str)) & (np.char.count(image, "|") == 0)
        for s in cfg["evaluation"]["external_sets"]:
            here = np.flatnonzero(known & (data["dataset"] == s["dataset"]))
            for task, view in s["views"].items():
                if len(here) == 0 or s["split"] == "ood":
                    continue
                prob, y = aggregate(data[f"{task}_prob"][here], VIEWS[view])[:, None], view_label(data[f"{task}_labels"][here], VIEWS[view])
                pred = Predictions(prob, prob, prob.argmax(2), 1 - prob.max(2), y, data["patient"][here], here, {}).labelled()
                names = [m for m in EXTERNAL_METRICS if m in metric_names(prob.shape[2], ordinal=task == "dr")]
                head = {"encoder": path.stem.removeprefix("stage1_"), "backbone": backbone, "set": s["name"], "task": task, "n": len(pred.y)}
                rows += [head | {"metric": m} | v for m, v in summarise(pred, names, replicates).items()]
    return rows


def other_seeds(seeds: dict[str, list[int]]) -> list[str]:
    """Finished runs that were not repeated with the seeds of the full model, so that a comparison would be uneven."""
    return sorted(n for n, own in seeds.items() if own and seeds[FULL] and own != seeds[FULL])


def finished_meanwhile(cfg: dict, seeds: dict[str, list[int]]) -> list[str]:
    """Runs with more finished seeds than at the start: every file is read when it is needed, so the tables would not fit together."""
    return [n for n, before in seeds.items() if finished_seeds(cfg, n) != before]


def main(cfg: dict, replicates: int, workers: int, paired_replicates: int = PAIRED_REPLICATES) -> None:
    folder = resolve(cfg["paths"]["results"]).parent / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    if all(finished_seeds(cfg, s) for s in SOURCES):
        late_fusion(cfg)
    names = [n for group in GROUPS.values() for n in group] + list(WEIGHTS)
    seeds = {n: finished_seeds(cfg, n) for n in names}
    available = {n for n in names if seeds[n]}
    print(f"{len(available)} of {len(names)} runs have at least one complete seed")
    if uneven := other_seeds(seeds):
        print(f"WARNING: other seeds than {FULL}: {', '.join(uneven)}")

    scope = [n for n in (FULL, UNPAIRED_ONLY, *SOURCES) if n in available]
    heads = [n for n in (*SOURCES, *WEIGHTS, FULL, UNPAIRED_ONLY) if n in available]
    few = {t: (PRIMARY[t], *SECONDARY[t], "ece") for t in PRIMARY}
    jobs = [(cfg, n, t, "paired", "complete", "primary", None, replicates) for n in names if n in available for t in PRIMARY]
    jobs += [(cfg, n, t, "paired", "complete", "all", None, replicates) for n in heads for t in PRIMARY]
    jobs += [(cfg, n, "dme", "paired", "complete", "diabetic", None, replicates) for n in heads]
    jobs += [(cfg, n, t, "paired", "complete", "wide", None, replicates) for n in heads for t in PRIMARY]
    jobs += [(cfg, n, t, "paired", c, "primary", few[t], replicates) for n in (*ROBUSTNESS, *(c for c in PUBLISHED_CHECKS if c in available)) for t in PRIMARY for c in CONDITIONS]
    jobs += [(cfg, n, t, "paired", f"rule_{r}", "primary", few[t], replicates) for n in (FULL, UNPAIRED_ONLY) for t in PRIMARY for r in RULES]
    jobs += [(cfg, n, "dr", "paired", LEVEL_CUTS, "primary", DECISION_METRICS, replicates) for n in ON_THE_CURVES if n in available]
    jobs += [(cfg, n, t, "paired", UNCALIBRATED, "primary", ("ece", "nll"), replicates) for n in CALIBRATION_RUNS if n in available for t in PRIMARY]
    external = [(s["name"], t) for s in cfg["evaluation"]["external_sets"] for t in s["views"]]
    jobs += [(cfg, n, t, s, "complete", "all", EXTERNAL_METRICS, replicates) for n in scope for s, t in external]
    contrasts = only_complete_families(comparison_jobs(cfg, available, paired_replicates), seeds)
    evidential = [n for n in (FULL, UNPAIRED_ONLY) if n in available]
    judged = [n for n in (FULL, SAME_PATIENTS, UNPAIRED_ONLY) if n in available]
    with ProcessPoolExecutor(workers) as pool:
        gains = pool.submit(gains_by_length, cfg, paired_replicates)
        files = {name: [pool.submit(rows_of, cfg, n, replicates) for n in runs] for name, rows_of, runs in (
            ("reliability", reliability_transfer, judged), ("discount", discount_effect, evidential), ("ood", out_of_scope, scope))}
        metrics = [row for rows in pool.map(describe, jobs, chunksize=4) for row in rows]
        differences = [row for rows in pool.map(contrast, contrasts, chunksize=1) for row in rows] + gains.result()
    pd.DataFrame(metrics).to_csv(folder / "metrics.csv", index=False)
    (folder / "comparisons.csv").unlink(missing_ok=True)  # those of an earlier analysis must not stay
    if differences:
        correct(pd.DataFrame(differences)).to_csv(folder / "comparisons.csv", index=False)
    classical_tests(cfg, available).to_csv(folder / "tests.csv", index=False)
    for name, parts in files.items():
        pd.DataFrame([row for part in parts for row in part.result()]).to_csv(folder / f"{name}.csv", index=False)
    pd.DataFrame([r for n in evidential for r in evidence_shares(cfg, n)]).to_csv(folder / "evidence.csv", index=False)
    pd.DataFrame([r for n in CHOICES if n in available for r in analysis_choices(cfg, n)]).to_csv(folder / "choices.csv", index=False)
    pd.DataFrame(encoder_tests(cfg, replicates)).to_csv(folder / "encoders.csv", index=False)
    print(f"wrote {len(metrics)} metrics and {len(differences)} comparisons to {folder}")
    if late := finished_meanwhile(cfg, seeds):
        print(f"WARNING: finished during this analysis: {', '.join(late)}. Repeat it when the grid has ended.")


if __name__ == "__main__":
    arguments = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arguments.add_argument("--replicates", type=int, default=1000, help="bootstrap replicates of the intervals")
    arguments.add_argument("--paired-replicates", type=int, default=PAIRED_REPLICATES, help="bootstrap replicates of the comparisons, whose p-values need more of them")
    arguments.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 2) // 2)), help="processes, each needs about 1 GB of memory; Windows allows at most 61")
    args, config = config_from_args(arguments)
    main(config, args.replicates, args.workers, args.paired_replicates)
