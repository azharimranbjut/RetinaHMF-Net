"""Paper tables as CSV, Markdown and LaTeX in results/tables, from the files of experiments.analyse.

    python -I run.py experiments.make_tables

Values are means over seeds with the patient-level bootstrap 95 % interval in brackets. The files of
an earlier run are removed first, so that a table without data cannot stay behind.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.analyse import (
    CALIBRATION_RUNS, CONDITIONS, CONVENTIONAL, DR_ONLY, EXTERNAL_METRICS, FEW_PAIRS, FEW_PUBLISHED, FEWER_PAIRS, FIELD_PAIRS, FULL, GAIN, GAIN_OF_PAIRS, LENGTH_PAIRS,
    LEVEL_CUTS, ON_THE_CURVES, PRIMARY, PUBLISHED, PUBLISHED_CHECKS, PUBLISHED_PAIRS, ROBUSTNESS, SITUATION_PAIRS, START_PAIRS, UNCALIBRATED, UNPAIRED_IMAGES, UNPAIRED_ONLY,
)
from experiments.late_fusion import SOURCES, WEIGHTS
from experiments.run_experiments import CURVES, FRACTIONS, GROUPS, STARTS
from models import published as rebuilt
from models.uncertainty_fusion import LOGIT_LIMIT, RULES
from preprocessing.build_manifest import WITHOUT_PATIENT_NUMBERS
from preprocessing.images import WIDE_FIELD_SHARE
from training.anchor import ANCHOR
from training.transforms import SEEN, UNSEEN
from utils.config import config_from_args, resolve

NAMES = {
    FULL: "RetinaHMF-Net", UNPAIRED_ONLY: "RetinaHMF-Net, no paired training eyes",
    "unimodal_fundus": "Fundus only", "unimodal_oct": "OCT only",
    "fusion_best_single": "Modality chosen on the validation fold", "fusion_fixed_weight": "One fixed weight per task",
    "fusion_concat": "Concatenation", "fusion_gated": "Gated multimodal unit", "fusion_bilinear": "Low-rank bilinear",
    "fusion_cross_attention": "Cross-attention", "fusion_transformer": "Multimodal transformer",
    "fusion_average": "Probability average", "fusion_product": "Product of experts", "fusion_dempster": "Dempster's rule",
    "fusion_concat_joint_only": "Concatenation, joint answer only", "fusion_transformer_joint_only": "Multimodal transformer, joint answer only",
    "ablation_baseline": "Baseline: concatenation, pairs only", "ablation_hsl": "+ HSL", "ablation_hsl_pspl": "+ HSL + PSPL",
    "ablation_hsl_pspl_tcuf": "+ HSL + PSPL + TCUF (without MMRD)", "ablation_no_hsl": "Without HSL (pairs only)",
    "ablation_no_pspl": "Without PSPL", "ablation_no_tcuf": "Without TCUF",
    "mechanism_label_set_loss": "Likelihood of the label set", "mechanism_label_resolved_partitions": "Partitions chosen per label",
    "mechanism_softplus_evidence": "Softplus evidence", "mechanism_stronger_kl": "Ten times larger weight of the KL term", "mechanism_exact_labels_only": "Exact labels only",
    "mechanism_double_counting": "Shared evidence added twice", "mechanism_no_conflict": "No conflict discount",
    "mechanism_evidence_conflict": "Conflict scales the evidence", "mechanism_no_reliability": "No reliability",
    "mechanism_reliability_same_patients": "Reliability learned with the evidence",
    "mechanism_no_synergy": "No synergistic evidence", "mechanism_no_alignment": "No contrastive alignment",
    "mechanism_no_distillation": "No distillation", "mechanism_confidence_weighted_distillation": "Confidence-weighted distillation",
    "balance_uncertainty": "Uncertainty weighting", "balance_gradnorm": "Gradient normalization", "balance_pcgrad": "Projection of conflicting gradients",
    "single_task_dr": "DR task only in stage 3", "single_task_dme": "DME task only in stage 3",
    "efficiency_pairs_only_100": "RetinaHMF-Net, pairs only", "efficiency_no_pairing_100": "RetinaHMF-Net, pairing hidden",
    "efficiency_primary_pairs_100": "Pairs of the primary population only",
    "efficiency_product_0": "Product of experts, no paired training eyes", "efficiency_concat_0": "Concatenation, no paired training eyes",
    "efficiency_transformer_0": "Multimodal transformer, no paired training eyes",
    "endtoend_early": "Early fusion, end to end", "endtoend_concat": "Concatenation, end to end",
    "field_whole": "RetinaHMF-Net, whole photographs", "field_whole_no_pairs": "No paired training eyes, whole photographs",
    "field_whole_concat": "Concatenation, whole photographs", "field_whole_fundus": "Fundus only, whole photographs",
    "length_retinahmf": "RetinaHMF-Net, longer training", "length_no_pairs": "No paired training eyes, longer training",
    "length_concat": "Concatenation, longer training", "length_product": "Product of experts, longer training",
    "length_fundus": "Fundus only, longer training", "length_oct": "OCT only, longer training",
    "published_eyemost": "EyeMoSt+, reimplemented", "published_imdr": "IMDR, reimplemented", "published_edrl": "EDRL, reimplemented",
    "published_focus": "FOCUS, reimplemented", "check_eyemost_no_ranking": "EyeMoSt+ without its ranking loss",
    "check_eyemost_longer": "EyeMoSt+, longer training", "check_eyemost_summed": "EyeMoSt+, summed ranking loss",
    "check_eyemost_summed_longer": "EyeMoSt+, summed ranking loss, longer", "check_imdr_no_bound": "IMDR without its mutual information term",
    "check_edrl_no_js": "EDRL without its Jensen-Shannon divergence",
}
FEW_NAMES = dict(zip(FEW_PUBLISHED, (f"{NAMES[n]}, 10% of the pairs" for n in (FULL, "fusion_concat", *PUBLISHED))))
# Outside the ablation table, "+ HSL + PSPL + TCUF (without MMRD)" and "No distillation" would not say which network they belong to.
FULL_NAMES = {"ablation_hsl_pspl_tcuf": "RetinaHMF-Net without MMRD", "mechanism_no_distillation": "RetinaHMF-Net without distillation"}
CURVE_NAMES = {
    "retinahmf": "RetinaHMF-Net", "no_pairing": "RetinaHMF-Net, pairing hidden", "pairs_only": "RetinaHMF-Net, pairs only",
    "pairs_no_reliability": "RetinaHMF-Net, pairs only, no reliability",
    "product": "Product of experts", "concat": "Concatenation", "transformer": "Multimodal transformer",
    "endtoend": "Concatenation, end to end from ImageNet weights",
}
START_NAMES = {
    "retinal": "End-to-end network from our encoders", "retinal_small_rate": "The same with a ten times smaller learning rate",
    "retinal_frozen": "The same with frozen encoders",
}
POINTS = {f"efficiency_{c}_{round(100 * f)}": (c, round(100 * f)) for c in CURVES for f in FRACTIONS} | {full: (c, 100) for c, (_, full) in CURVES.items()}
CHOICE_NAMES = {
    "as_reported": "As reported", "calibrated": "Calibrated", "mean_of_folds": "Mean of folds",
    "wide_field_eyes": "Wide-field eyes", "other_cuts": "Other cuts",
}
RULE_NAMES = {
    "probability_average": "Probability average", "product_of_experts": "Product of experts", "dempster": "Dempster's rule",
    "evidence_average": "Evidence average", "evidence_sum": "Evidence sum", "cautious": "Class-wise maximum of all evidence",
    "shared_sum": "Shared evidence added twice", "shared_max": "Shared evidence: class-wise maximum", "shared_mean": "Shared evidence: mean",
    "shared_min": "Shared evidence: class-wise minimum", "no_conflict": "No conflict discount", "evidence_conflict": "Conflict scales the evidence",
}
CONDITION_NAMES = {
    "complete": "Complete", "missing_oct": "OCT missing", "missing_fundus": "Fundus missing",
    "degraded_fundus_seen": "Fundus degraded", "degraded_oct_seen": "OCT degraded", "degraded_both_seen": "Both degraded",
    "degraded_fundus_unseen": "Fundus degraded, new type", "degraded_oct_unseen": "OCT degraded, new type",
    "degraded_both_unseen": "Both degraded, new types",
}
METRIC_NAMES = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced acc.", "macro_f1": "Macro F1", "sensitivity": "Sensitivity",
    "specificity": "Specificity", "qwk": "QWK", "auroc": "AUROC", "auprc": "AUPRC", "ece": "ECE", "brier": "Brier", "nll": "NLL",
    "aurc": "AURC", "error_auroc": "Error AUROC",
}
HELD_OUT_METRICS = {"qwk": "QWK", "auroc": "AUROC", "nll": "NLL", "accuracy": "Accuracy", "reliability": "Mean reliability"}
BACKBONES = {"convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-Tiny", "resnet50": "ResNet-50", "efficientnet_b3": "EfficientNet-B3", "resnet18": "ResNet-18"}
TASKS = {"dr": "DR", "dme": "DME"}
VIEW_NAMES = {"dr_five": "DR, 5 grades", "dme_binary": "DME", "oct_four": "DME, 4 classes", "dme_centre": "DME, 3 classes"}  # of the sets with one modality
INTERVAL = re.compile(r"([-+]?[\d.]+) (\[[^\]]*\])")
MINUS, RANGE = re.compile(r"(?<![\w.)\]])-(?=\d)"), re.compile(r"(?<=\d)-(?=\d)")  # -0.5 and 1-3
PAGE_ROWS, STACKED_ROWS, LAST_ROWS = 40, 15, 4  # longer tables run over several pages, and their last rows stay together; the second limit is for rows with their intervals below
IN_TEXT = {"02_datasets"}  # this table stays in one piece, because the pages of the text are higher
LONG_TEXT = 60  # characters from which on the text of a column wraps
WIDE, LONG_NAME, LONG_CELL = 120, 13, 26  # a table of so many characters is crowded; a column name or a cell of so many takes two lines
LABEL_NAMES = {  # label sets by the name that their dataset uses, in the order of the classes
    "dr": {"0": "0", "1": "1", "1|2|3": "1-3", "2": "2", "3": "3", "4": "4"},
    "dme": {"0": "normal", "0|3|4": "no DME", "1": "spared", "2": "involved", "1|2": "DME", "3": "CNV", "4": "drusen"},
}
SET_NAMES = {
    "ddr": "DDR", "idrid": "IDRiD", "deepdrid": "DeepDRiD", "kermany": "OCT2017", "mmrdr_oct": "MMRDR (OCT)", "octdl": "OCTDL",
    "duke": "Duke", "paired": "OCT-AND-EYE-FUNDUS",
}
# Words for the columns and values of the analysis files that become a table as they are.
COLUMNS = {
    "run": "Method", "b": "Compared with", "component": "Component", "dataset": "Dataset", "task": "Task", "modality": "Answer from", "patches": "Patches of", "label": "Label",
    "population": "Eyes or images", "images": "Images", "eyes": "Eyes", "n": "n", "cue": "Cue", "method": "Explanation", "test": "Test", "reference": "Reference",
    "error_rate": "Error rate", "mean_reliability": "Mean reliability", "mean_conflict": "Mean conflict", "fundus_only": "Private, fundus", "oct_only": "Private, OCT",
    "shared": "Shared", "synergy": "Synergistic", "outside": "Images outside the scope", "n_inside": "n inside", "n_outside": "n outside", "auroc": "AUROC",
    "sd": "SD over the seeds", "only_a": "Right: full model only", "only_b": "Right: other only", "auc_a": "AUROC, full model", "auc_b": "AUROC, other", "z": "z", "p": "p",
    "area": "Area under the curve", "parameters_m": "Parameters (M)", "gmacs": "Operations (GMACs)", "median_ms": "Median (ms)", "lowest_ms": "Fastest round (ms)", "highest_ms": "Slowest round (ms)",
    "nll_with": "NLL with the discount", "nll_without": "NLL without it", "patients": "Patients", "ill": "With disease", "referred": "Referred", "wrong": "Wrong",
    "wrong_and_referred": "Wrong and referred", "wrong_and_not_referred": "Wrong, not referred", "missed": "Disease missed",
    "missed_and_not_referred": "Missed, not referred", "false_alarms": "False alarms", "false_alarms_and_not_referred": "False alarms, not referred",
}
VALUES = {
    "run": NAMES, "b": NAMES, "task": TASKS | {"either": "At least one"}, "dataset": SET_NAMES, "population": {"all": "All", "mixed block": "Primary eyes"},
    "cue": {"patient number": "patient ID"},
}
# Every family of tests in experiments.analyse.comparison_jobs: what it compares, and whether it was planned before its values were known.
FAMILIES = {
    "modality": ("RetinaHMF-Net against each single modality", "yes"),
    "modality, eyes with DR": ("The same, DME among the eyes with DR", "yes"),
    "wide-field eyes": ("Main comparisons on the wide-field eyes", "after runs of an earlier version"),
    "fusion": ("RetinaHMF-Net against the other fusion methods", "yes"),
    "fusion methods, fewer pairs": ("The same with an equal share of the paired patients", "no"),
    "gain of the pairs": ("Fusion methods with pairs against without pairs", "no"),
    "unpaired against paired training": ("No paired training eyes against other training data", "yes"),
    "one image, no paired eyes": ("No paired training eyes, both images against one", "yes"),
    "longer training without pairs": ("No paired training eyes, longer training", "no"),
    "DR cuts, no paired eyes": ("No paired training eyes, fitted DR cuts", "after the first seed"),
    "DR cuts, other fusion methods": ("The same for three other fusion methods", "no"),
    "which pairs matter": ("Hidden pairing, pairs of the primary population", "yes"),
    "unpaired images in stage 3": ("Stage 3 with against without unpaired images", "no"),
    "end-to-end training on few pairs": ("End-to-end network on few pairs", "after its first results on all pairs"),
    "start from the retinal encoders": ("RetinaHMF-Net against end-to-end networks from our encoders", "after all other results"),
    "effect of the start": ("End-to-end network from our encoders against ImageNet weights", "after all other results"),
    "field match": ("Central part against whole wide-field photographs", "after runs of an earlier version"),
    "training length": ("Longer against usual joint training", "yes"),
    "ablation": ("RetinaHMF-Net against variants without components", "yes"),
    "mechanism": ("RetinaHMF-Net against other design decisions", "yes, two rows after first results"),
    "balancing": ("RetinaHMF-Net against other task balancing", "yes"),
    "fusion rule, same weights": ("Fusion rules on the same network", "yes"),
    "fusion rule, no paired eyes": ("Fusion rules, no paired training eyes", "yes"),
    "fusion methods, missing_oct": ("Fusion methods, OCT missing", "no"),
    "fusion methods, missing_fundus": ("Fusion methods, fundus missing", "no"),
    "fusion methods, degraded_both_seen": ("Fusion methods, both images degraded", "no"),
    "fusion methods, degraded_both_unseen": ("Fusion methods, both images degraded, new types", "no"),
    "published models": ("RetinaHMF-Net against four published models", "after all earlier results"),
    "published models, few pairs": ("The same with a tenth of the paired patients", "after all earlier results"),
    "published models against concatenation": ("Concatenation against four published models", "after all earlier results"),
    "published models against one image": ("Better image of each task against four published models", "after all earlier results"),
    "published models, missing_oct": ("Published models, OCT missing", "after all earlier results"),
    "published models, missing_fundus": ("Published models, fundus missing", "after all earlier results"),
    "published models, degraded_both_seen": ("Published models, both images degraded", "after all earlier results"),
    "published models, degraded_both_unseen": ("Published models, both images degraded, new types", "after all earlier results"),
    "training with single images": ("Training with against without single images", "no"),
    "two parts of MMRD": ("Labels and distillation of MMRD, one by one", "no"),
}


def backbone_name(timm_name: str) -> str:
    return next((name for start, name in BACKBONES.items() if timm_name.startswith(start)), timm_name)


def rounded(value: float, digits: int, sign: str = "") -> str:
    """The number as text; a value that rounds to zero has no sign."""
    text = f"{value:{sign}.{digits}f}"
    return text if float(text) else text.lstrip("+-")


def change(row: pd.Series, digits: int = 3) -> str:
    """A difference with its sign and its interval."""
    return f"{rounded(row['difference'], digits, '+')} [{rounded(row['low'], digits)}, {rounded(row['high'], digits)}]"


def interval(row: pd.Series, digits: int = 3) -> str:
    """Value and interval; the ECE has none, see evaluation/results.summarise."""
    value = rounded(row["estimate"], digits)
    return value if pd.isna(row["low"]) else f"{value} [{rounded(row['low'], digits)}, {rounded(row['high'], digits)}]"


def p_text(p: float) -> str:
    return "" if not np.isfinite(p) else "<0.001" if p < 0.001 else f"{p:.3f}"


class Results:
    """Lookup in the long tables; missing runs give empty cells, so partial grids can be shown too."""

    def __init__(self, folder: Path) -> None:
        self.metrics = pd.read_csv(folder / "metrics.csv")
        path = folder / "comparisons.csv"
        self.differences = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["family", "a", "b", "condition_b", "task", "metric"])
        self.index = self.metrics.set_index(["run", "set", "condition", "population", "task", "metric"]).sort_index()
        paired = self.metrics[(self.metrics["set"] == "paired") & (self.metrics["condition"] == "complete")]
        self.seeds = paired.groupby("run")["models"].max().to_dict()
        written = (folder / "metrics.csv").stat().st_mtime
        newer = sum(p.stat().st_mtime > written for p in folder.parent.glob("runs/*/seed*/fold*/training.json"))
        if newer:
            print(f"WARNING: {newer} runs are newer than the statistics; start experiments.analyse again")

    def name(self, run: str, text: str | None = None) -> str:
        """The method, with the number of its seeds as long as other methods have more of them."""
        own, most, text = self.seeds.get(run, 0), max(self.seeds.values(), default=0), text or NAMES[run]
        return text if own in (0, most) else f"{text} ({own} of {most} seeds)"

    def short(self, runs) -> str:
        """Addition to a caption as long as some networks on the curves have fewer seeds than others."""
        most = max(self.seeds.values(), default=0)
        few = [(*POINTS[n], self.seeds[n]) for n in dict.fromkeys(runs) if n in POINTS and 0 < self.seeds.get(n, 0) < most]
        words = [f"{CURVE_NAMES[c]}, {share}% of the pairs ({own} of {most})" for c, share, own in few]
        return f". Not all seeds are finished: {'; '.join(words)}" if words else ""

    def row(self, run: str, task: str, metric: str, dataset: str = "paired", condition: str = "complete", population: str = "primary") -> pd.Series | None:
        key = (run, dataset, condition, population, task, metric)
        return self.index.loc[key] if key in self.index.index else None

    def cell(self, *args, **kwargs) -> str:
        row = self.row(*args, **kwargs)
        return "" if row is None else interval(row)

    def has(self, run: str) -> bool:
        return bool((self.metrics["run"] == run).any())

    def difference(self, family: str, b: str, task: str, condition: str = "complete", a: str | None = None, metric: str | None = None, p: str = "p_holm") -> tuple[str, str]:
        """Difference and p-value; ``a`` is needed only in a family that compares the same second method with several others."""
        d = self.differences
        hit = d[(d["family"] == family) & (d["b"] == b) & (d["condition_b"] == condition) & (d["task"] == task) & (d["metric"] == (metric or PRIMARY[task]))]
        hit = hit if a is None else hit[hit["a"] == a]
        if hit.empty:
            return "", ""
        r = hit.iloc[0]
        return change(r), p_text(r[p])


def performance(r: Results, runs: list[str], task: str, metrics: list[str], population: str = "primary") -> pd.DataFrame:
    return pd.DataFrame([
        {"Method": r.name(n)} | {METRIC_NAMES[m]: r.cell(n, task, m, population=population) for m in metrics} for n in runs if r.has(n)
    ])


def both_tasks(r: Results, runs: list[str]) -> pd.DataFrame:
    """Three metrics of each task side by side."""
    shown = [(t, m) for t, metrics in (("dr", ("qwk", "auroc", "macro_f1")), ("dme", ("auroc", "auprc", "macro_f1"))) for m in metrics]
    return pd.DataFrame([{"Method": r.name(n)} | {f"{TASKS[t]} {METRIC_NAMES[m]}": r.cell(n, t, m) for t, m in shown} for n in runs if r.has(n)])


def with_differences(r: Results, family: str, runs: list[str], nll: bool = False, joint: bool = False) -> pd.DataFrame:
    """Primary metric of both tasks, the difference full model minus row, its Holm-adjusted p-value, and if wanted the p-value of the joint
    correction with all other fusion methods and by how much the full model lowers the NLL."""
    rows = []
    for n in runs:
        if not r.has(n):
            continue
        row = {"Method": r.name(n)}
        for t, label in TASKS.items():
            delta, p = r.difference(family, n, t)
            row |= {f"{label} {METRIC_NAMES[PRIMARY[t]]}": r.cell(n, t, PRIMARY[t]), f"RetinaHMF-Net minus row ({label})": delta, f"p, Holm ({label})": p}
            if joint:
                row[f"p, joint ({label})"] = r.difference(family, n, t, p="p_joint")[1]
            if nll:
                row[f"NLL gain of RetinaHMF-Net ({label})"] = r.difference(family, n, t, metric="nll")[0]
        rows.append(row)
    return pd.DataFrame(rows)


def ablation_details(r: Results) -> pd.DataFrame:
    """Macro F1-score and NLL of every network of the ablation. Nothing shrinks a table of several pages, so that only DR has room for the difference in the macro F1-score."""
    rows = []
    for family, runs in (("", [FULL]), ("ablation", GROUPS["ablation"]), ("mechanism", GROUPS["mechanism"])):
        for n in filter(r.has, runs):
            row = {"Method": r.name(n)}
            for t, label in TASKS.items():
                row |= {f"{label} Macro F1": r.cell(n, t, "macro_f1")} | ({f"Macro F1 gain of RetinaHMF-Net ({label})": r.difference(family, n, t, metric="macro_f1")[0]} if t == "dr" else {})
                row |= {f"{label} NLL": r.cell(n, t, "nll"), f"NLL gain of RetinaHMF-Net ({label})": r.difference(family, n, t, metric="nll")[0]}
            rows.append(row)
    return pd.DataFrame(rows)


def calibration_table(r: Results, task: str) -> pd.DataFrame:
    """Calibration and selective prediction; the last two columns judge the probabilities before the calibration."""
    runs = [n for n in CALIBRATION_RUNS if r.has(n)]
    before = {f"{METRIC_NAMES[m]}, uncalibrated": [r.cell(n, task, m, condition=UNCALIBRATED) for n in runs] for m in ("ece", "nll")}
    return performance(r, runs, task, ["ece", "brier", "nll", "aurc", "error_auroc"]).assign(**before)


def contrasts(r: Results, family: str) -> pd.DataFrame:
    """All metrics of one family of comparisons; only the primary ones carry an adjusted p-value.

    evaluation/results.compare turns the sign of metrics for which lower is better.
    """
    rows = r.differences[r.differences["family"] == family]

    def words(run: str, condition: str) -> str:
        if condition == GAIN:
            return f"Gain by longer training, {'no paired eyes' if LENGTH_PAIRS[run] == UNPAIRED_ONLY else NAMES[LENGTH_PAIRS[run]]}"
        if condition in ("complete", LEVEL_CUTS, UNCALIBRATED):
            return r.name(run) + (", fitted cuts" if condition == LEVEL_CUTS else "")
        return f"The same, {CONDITION_NAMES[condition]}"

    return pd.DataFrame([
        {"First": words(x["a"], x["condition_a"]), "Second": words(x["b"], x["condition_b"]), "Task": TASKS[x["task"]],
         "Metric": METRIC_NAMES[x["metric"]] + (", uncalibrated" if x["condition_a"] == UNCALIBRATED else ""),
         "Advantage of the first": change(x), "p (Holm)": p_text(x["p_holm"])}
        for _, x in rows.iterrows()
    ])


def twin_table(r: Results, family: str, twins: dict[str, str], words: tuple[str, str], usual: int) -> pd.DataFrame:
    """Runs that differ in one setting side by side, difference first minus second; ``usual`` says which of the two gives the row its name."""
    rows = []
    for pair in twins.items():
        if not all(r.has(n) for n in pair):
            continue
        row = {"Method": r.name(pair[usual])}
        for t, label in TASKS.items():
            name, (delta, p) = f"{label} {METRIC_NAMES[PRIMARY[t]]}", r.difference(family, pair[1], t)
            row |= {f"{name}, {word}": r.cell(n, t, PRIMARY[t]) for word, n in zip(words, pair)}
            row |= {f"Difference ({label})": delta, f"p, Holm ({label})": p, f"NLL gain ({label})": r.difference(family, pair[1], t, metric="nll")[0]}
        rows.append(row)
    return pd.DataFrame(rows)


def choices_table(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return rows
    head = {"Method": rows["run"].map(NAMES | FEW_NAMES), "Metric": [f"{TASKS[t]} {METRIC_NAMES[m]}" for t, m in zip(rows["task"], rows["metric"])]}
    rows = rows.assign(other_cuts=rows[LEVEL_CUTS].fillna(rows["most_likely_class"]))
    return pd.DataFrame(head | {name: rows[key].map(lambda v: "" if pd.isna(v) else f"{v:.3f}") for key, name in CHOICE_NAMES.items()})


def fusion_note(cfg: dict, r: Results) -> str:
    t, exception = cfg["train"], ", except the two end-to-end networks," if any(r.has(n) for n in CONVENTIONAL) else ""
    return (f"All trained fusion methods{exception} share the encoders, the training patients, and the {t['steps']} steps of the joint training. RetinaHMF-Net keeps "
            f"{100 * t['reliability_share']:.0f}% of these patients for its reliability, which it learns in {t['reliability_steps']} further steps. The rows with "
            "the chosen modality and with one fixed weight combine the two single-modality networks with weights from the validation fold")


def eyes(r: Results, task: str, population: str = "primary") -> str:
    """Number of eyes behind a table, as the analysis counted them."""
    row = r.row(FULL, task, PRIMARY[task], population=population)
    return "" if row is None else f"{int(row['n'])} "


def readable(frame: pd.DataFrame, estimate: str = "AUROC", digits: int = 3) -> pd.DataFrame:
    """An analysis file in the words of the paper, with an estimate and its interval in one column."""
    out = {}
    for column in frame.columns.difference(["low", "high"], sort=False):
        values = frame[column]
        if column == "estimate":
            out[estimate] = [interval(x, digits) for _, x in frame.iterrows()]
        elif column == "p":
            out[COLUMNS[column]] = values.map(p_text)
        elif pd.api.types.is_numeric_dtype(values):
            places = 0 if (values.dropna() % 1 == 0).all() else digits  # counts become floats next to empty cells
            out[COLUMNS[column]] = values.map(lambda v: "" if pd.isna(v) else f"{v:.{places}f}")
        else:
            words = values.map(lambda v: VALUES.get(column, {}).get(v, v)).str.replace("harmonised", "harmonized").str.replace(r"\boct\b", "OCT", regex=True)
            out[COLUMNS[column]] = words.str[:1].str.upper() + words.str[1:]
    return pd.DataFrame(out)


def dataset_table(cfg: dict) -> pd.DataFrame:
    """One row for each dataset and task: how many records of every class each step of the study has."""
    table = pd.read_csv(resolve(cfg["paths"]["manifest"]), dtype=str, keep_default_na=False)
    steps = {"train": "Stage 1", "val": "Stage 1", "fuse": "Stage 3", "test": "Test", "external": "Test", "cv": "Test", "ood": "ood"}
    table = table.assign(step=table["split"].map(steps)).dropna(subset="step")  # no result uses the images of the split "dev"
    rows, empty = [], dict.fromkeys(("Dataset", "Patients", "Labels", "Stage 1", "Stage 3", "Test"), "")
    for dataset, part in table.groupby("dataset", sort=False):
        inside, outside = part[part["step"] != "ood"], int((part["step"] == "ood").sum())
        patients = "n/a" if dataset in WITHOUT_PATIENT_NUMBERS else str(inside["patient_id"].nunique())
        first = len(rows)
        for task, title in (("dr", "DR "), ("dme", "")):
            names = {key: name for key, name in LABEL_NAMES[task].items() if (inside[task] == key).any()}
            if names:
                counts = {step: "/".join(str((labels == key).sum()) for key in names) for step, labels in inside.groupby("step")[task]}
                rows.append(empty | {"Labels": title + "/".join(names.values())} | counts | ({"Stage 3": "other folds"} if (inside["split"] == "cv").all() else {}))
        if outside:
            others = "" if dataset in WITHOUT_PATIENT_NUMBERS else str(part.loc[part["step"] == "ood", "patient_id"].nunique())
            rows.append(empty | {"Patients": others, "Labels": "out of scope", "Test": str(outside)})
        rows[first] |= {"Dataset": SET_NAMES.get(dataset, dataset), "Patients": patients}
    return pd.DataFrame(rows)


def copied_parameters(cfg: dict) -> float:
    """Millions of frozen parameters that the fusion network of FOCUS copies from its anchor."""
    return sum(p.numel() for p in rebuilt.AnchorFusion(cfg["model"]["dim"], cfg["model"]).parameters()) / 1e6


def configuration_table(cfg: dict) -> pd.DataFrame:
    """Size and measured cost of every stage; the run files hold the measurements."""
    results, rows = resolve(cfg["paths"]["results"]), []
    for path in sorted(results.parent.glob("stage1_*.json")):
        info = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "Component": f"Stage 1, {'OCT' if path.stem.startswith('stage1_oct') else 'fundus'}{', only for FOCUS' if path.stem.endswith('_scratch') else ''}", "Backbone or input": backbone_name(info["backbone"]),
            "Parameters (M)": f"{info.get('parameters_m', float('nan')):.2f}", "Training images": info["train_rows"], "Time (min)": f"{info['seconds'] / 60:.1f}",
        })
    for name in (FULL, "fusion_concat", "fusion_transformer", "unimodal_oct", *PUBLISHED):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in (results / name).glob("seed*/fold*/training.json")]
        if runs:
            anchors = [x.get("anchor", {"seconds": 0.0, "vector_seconds": 0.0, "parameters": {"total_m": 0.0}}) for x in runs]  # the extra network of FOCUS
            rows.append({
                "Component": f"Stage 3, {NAMES[name]}", "Backbone or input": "stored tokens" + (" and pixels" if "anchor" in runs[0] else ""),
                "Parameters (M)": f"{runs[0]['parameters']['fusion_m'] + anchors[0]['parameters']['total_m'] - ('anchor' in runs[0]) * copied_parameters(cfg):.2f}", "Training images": "",
                "Time (min)": f"{np.mean([x['seconds'] + a['seconds'] + a['vector_seconds'] for x, a in zip(runs, anchors)]) / 60:.2f}",
            })
    return pd.DataFrame(rows)


def settings_table(cfg: dict) -> pd.DataFrame:
    """Every setting of the paper's method, read from the configuration."""
    d, m, p, k, w, t = (cfg[x] for x in ("data", "model", "pretrain", "tokens", "loss", "train"))
    kinds = {"fundus": "Fundus", "oct": "OCT"}
    rows = []
    for kind, name in kinds.items():
        s, size = p[kind], d[f"{kind}_size"]
        rows += [("Stage 1", f"{name} encoder and input", f"{m[f'{kind}_backbone']}, {size} x {size} pixels"),
                 ("Stage 1", f"{name} training", f"{s['steps']} steps of {s['batch']} images, learning rate {s['lr']:g} (linear heads {10 * s['lr']:g}), weight average {s['ema']}")]
    rows.append(("Stage 1", "Regularization", f"weight decay {t['weight_decay']}, stochastic depth {m['drop_path']}, dropout 0.2"))
    if d["wide_field"] == "matched":
        rows.append(("Stage 2", "Wide-field photographs", f"central {100 * WIDE_FIELD_SHARE:.0f}% of the width"))
    rows += [
        ("Stage 2", "Views of each training image", f"{k['views_paired']} (paired), {k['views_unpaired']} (unpaired), at most {k['max_unpaired']} unpaired records of each dataset"),
        ("Stage 3", "Network", f"{m['dim']} dimensions, {m['heads']} attention heads, {m['queries']} queries for each task, dropout {m['dropout']}"),
        ("Stage 3", "Evidence", {"exp": f"exponential function of the logits, which are limited to {LOGIT_LIMIT:g}", "softplus": "softplus function of the logits"}[m["evidence"]]),
        ("Stage 3", "Batch", f"{d['batch_paired']} paired eyes, {d['batch_fundus']} fundus photographs, {d['batch_oct']} OCT records, at most {d['max_slices']} B-scans of each eye ({d['max_slices_eval']} in the test)"),
        ("Stage 3", "Reliability", f"learned afterward in {t['reliability_steps']} steps on {100 * t['reliability_share']:.0f}% of the training patients, who are used for nothing else"),
        ("Stage 3", "Training", f"{t['steps']} steps ({t['warmup_steps']} for the warm-up), learning rate {t['lr_head']:g}, weight decay {t['weight_decay']}, gradient norm at most {t['clip']:g}, weight average {t['ema']}"),
        ("Stage 3", "End-to-end networks", f"as in stage 3, but from the pixels of {d['batch_paired']} paired eyes, learning rate {GROUPS['endtoend'][CONVENTIONAL[0]]['train.lr_encoder']:g} for the encoders, which start from ImageNet weights or, in a later test, from those of stage 1 (also with {STARTS['retinal_small_rate']['train.lr_encoder']:.5f} and frozen)"),
        ("All stages", "Class balance", f"sampling weight of a record: number of records with the same label combination to the power of -{d['balance_power']}"),
        ("Loss", "KL term", f"{w['kl']}, rising during the first {100 * w['kl_warmup']:.0f}% of the training"),
        ("Loss", "Single-modality answers", f"supervision {w['subset']}, distillation {w['kd']}"),
        ("Loss", "Representation", f"alignment {w['align']} (temperature {w['temperature']}), orthogonality {w['orth']}, reconstruction {w['recon']}"),
        ("Loss", "Quality", w["quality"]),
        ("Augmentation", "Fundus", "rotation up to 30 degrees, shift up to 2.5%, scale 0.9 to 1.1, both flips, brightness, contrast and color 0.8 to 1.2"),
        ("Augmentation", "OCT", "rotation up to 8 degrees, shift up to 4%, scale 0.9 to 1.1, aspect ratio 0.8 to 1.25, horizontal flip, brightness, contrast and gamma"),
        ("Degradation", "Training", f"probability {d['degrade_prob']}, severity 0.2 to 1; " + "; ".join(f"{kinds[x]}: {', '.join(SEEN[x])}" for x in kinds)),
        ("Degradation", "Test", f"severity {cfg['evaluation']['severity']}, the same types and new ones; " + "; ".join(f"{kinds[x]}: {', '.join(UNSEEN[x])}" for x in kinds)),
    ]
    return pd.DataFrame(rows, columns=["Part", "Setting", "Value"])


def robustness_table(r: Results, task: str) -> pd.DataFrame:
    rows = []
    for n in ROBUSTNESS:
        if r.has(n):
            cells = {CONDITION_NAMES[c]: r.row(n, task, PRIMARY[task], condition=c) for c in ("complete", *CONDITIONS)}
            rows.append({"Method": FULL_NAMES.get(n) or r.name(n)} | {k: "" if v is None else f"{v['estimate']:.3f}" for k, v in cells.items()})
    return pd.DataFrame(rows)


def differences(r: Results, words: str, family: str, b: str, condition: str = "complete", a: str | None = None, nll: str = "") -> dict[str, str]:
    """One comparison in the primary metrics of both tasks and, under the head ``nll``, by how much the first method lowers the NLL."""
    cells = {}
    for t, label in TASKS.items():
        cells |= dict(zip((f"{words} ({label})", f"p, Holm ({label})"), r.difference(family, b, t, condition, a)))
        if nll:
            cells[f"{nll} ({label})"] = r.difference(family, b, t, condition, a, "nll")[0]
    return cells


def with_results(rows: list[tuple[dict, dict]]) -> pd.DataFrame:
    """Heads and cells of a table without the rows whose runs are missing."""
    return pd.DataFrame([head | cells for head, cells in rows if any(cells.values())])


def situation_table(r: Results) -> pd.DataFrame:
    """Differences between two methods if images are missing or degraded."""
    name = lambda n: FULL_NAMES.get(n) or r.name(n)
    return with_results([
        ({"Images": CONDITION_NAMES[c], "First": name(a), "Second": name(b)}, differences(r, "First minus second", family, b, c)) for family, c, a, b in SITUATION_PAIRS
    ])


def published_table(r: Results) -> pd.DataFrame:
    """The published models next to the full model and plain concatenation, with all pairs and with a tenth of the paired patients."""
    methods, rows = (FULL, "fusion_concat", *PUBLISHED, *PUBLISHED_CHECKS), []  # the checks have no runs with fewer pairs
    for share, runs in (("100%", methods), ("10%", FEW_PUBLISHED)):
        for n, run in zip(methods, runs):
            cells = {}
            for t, others in (("dr", ("macro_f1", "auroc")), ("dme", ("auprc",))):
                main = r.row(run, t, PRIMARY[t])
                cells |= {f"{TASKS[t]} {METRIC_NAMES[PRIMARY[t]]}": r.cell(run, t, PRIMARY[t]), f"SD of the {TASKS[t]} {METRIC_NAMES[PRIMARY[t]]}": "" if main is None else rounded(main["sd"], 3)}
                cells |= {f"{TASKS[t]} {METRIC_NAMES[m]}": r.cell(run, t, m) for m in others}
            rows.append(({"Paired patients": share, "Method": r.name(run, NAMES[n])}, cells))
    return with_results(rows)


def published_tests_table(r: Results) -> pd.DataFrame:
    """Every family with a published model except the main one, which has a table with the NLL."""
    rows = []
    for family, c, a, b in PUBLISHED_PAIRS:
        if family != "published models":
            few = b.endswith("_10")
            head = {"Paired patients": "10%" if few else "100%", "Images": CONDITION_NAMES[c], "First": NAMES[FULL if few else a], "Second": NAMES[b.removesuffix("_10")]}
            rows.append((head, differences(r, "First minus second", family, b, c, a)))
    one = [({"Paired patients": "100%", "Images": CONDITION_NAMES["complete"], "First": "Fundus only (DR), OCT only (DME)", "Second": NAMES[n]},
            differences(r, "First minus second", "published models against one image", n)) for n in PUBLISHED]
    return with_results(rows[: 2 * len(PUBLISHED)] + one + rows[2 * len(PUBLISHED) :])


def published_settings() -> pd.DataFrame:
    """What the reimplemented models use, read from models/published.py."""
    rows = [
        ("EyeMoSt+", "Distributions", "one normal-inverse-gamma distribution for each reported class and image (three classes for DR, two for DME), each parameter from its own network with one hidden layer of 64 units, delta and alpha at most 20 and beta at least 0.2 (released code)"),
        ("EyeMoSt+", "Loss weights", f"cross-entropy scaled by the evidence {rebuilt.ETA_WEIGHT:g}, ranking of the confidences {rebuilt.RANKING:g} (mean over the eyes, whereas the released code adds up the eyes of a batch), both likelihoods 1, against {rebuilt.FUSED_CE:g} for the cross-entropy of the fused answer, which the label loss of this study replaces; the label loss scores the reported classes"),
        ("IMDR", "Class proxies", f"{rebuilt.IMDR_DIM} dimensions, {rebuilt.IMDR_POINTS} sampled points of each class, mean over the {rebuilt.IMDR_TOP} most similar ones (released code)"),
        ("IMDR", "Loss weights", f"distillation 1 with temperature {rebuilt.IMDR_TAU:g} (paper); proxies {rebuilt.PROXY_WEIGHT / 2:g} for each image, KL divergence of the proxies {rebuilt.PROXY_KL:g} (released code); bound on the mutual information {rebuilt.MI_WEIGHT:g} (in the released code, this weight belongs to the loss that teaches its estimator, which has the weight 1 here), where an estimate below zero counts as zero (our choice)"),
        ("IMDR", "Other values", "the fused sample and each image start with the same weight in the attention, and a network with two layers of 128 units predicts the feature of a missing image (our choices)"),
        ("EDRL", "Essence points", f"{rebuilt.EDRL_POINTS} sampled points of each class, mean over the {rebuilt.EDRL_TOP} most similar ones, half of the features common (released code)"),
        ("EDRL", "Loss weights", f"matching {rebuilt.MATCHING:g}, KL divergence of the points {rebuilt.EDRL_KL:g}, cross-correlation {rebuilt.DECORRELATION:g} (off the diagonal {rebuilt.OFF_DIAGONAL:g}), discrepancy {rebuilt.DISTIL:g} (released code, the paper states no weights); Jensen-Shannon divergence {rebuilt.DISTIL * rebuilt.Edrl.js_weight:g} (our choice, the released code switches it off)"),
        ("EyeMoSt+, IMDR, EDRL", "Scale of the specific losses", f"the part of the label loss that the answers from both images receive, about one quarter, so that the published ratio to their cross-entropy is kept; for EyeMoSt+ divided by {rebuilt.FUSED_CE:g}, the published weight of this cross-entropy"),
        ("FOCUS", "Loss weights", f"grounding {rebuilt.GROUND:g}, orthogonality {rebuilt.ORTHOGONAL:g}, alignment {rebuilt.ALIGN:g} (not stated in the paper)"),
        ("FOCUS", "Other values", f"mean token of an image as input, one hidden layer of 128 units in the mappers, the fusion, and the routing, temperature of the routing {rebuilt.ROUTING_TEMPERATURE:g} and of the grounding {rebuilt.GROUNDING_TEMPERATURE:g}, central moments up to order {rebuilt.MOMENTS}, {rebuilt.FOCUS_HEADS} attention heads, dropout {rebuilt.FOCUS_DROPOUT:g} (not stated in the paper)"),
        ("FOCUS", "Synergy anchor", f"two ResNet-18 with concatenated features, trained from random weights on the unpaired images of stage 1 (8000 steps for photographs and 6000 for OCT, 64 images each, learning rate 0.0005) and then jointly from the pixels on the same paired patients and all unpaired training images, with the steps and labels of stage 3 and a learning rate of {ANCHOR['train.lr_encoder']:g} for the two ResNet-18 (architecture and training not stated in the paper)"),
    ]
    return pd.DataFrame(rows, columns=["Model", "Part", "Value"])


def unpaired_images_table(r: Results) -> pd.DataFrame:
    """What the unpaired images add in stage 3 to each share of the paired training patients."""
    rows, family, words = [], "unpaired images in stage 3", "With minus without"
    for _, b in UNPAIRED_IMAGES:
        curve, share = re.fullmatch(r"efficiency_(\w+)_(\d+)", b).groups()
        rows.append(({"Paired patients": f"{share}%", "Network without unpaired images": CURVE_NAMES[curve]},
                     differences(r, words, family, b, nll="NLL gain with the unpaired images") | {f"{words}, macro F1 (DR)": r.difference(family, b, "dr", metric="macro_f1")[0]}))
    return with_results(rows)


def few_pairs_table(r: Results) -> pd.DataFrame:
    """Unpaired images, alone or with a share of the pairs, against a conventional network that learns from this share of the pairs only."""
    rows = []
    for a, b in FEW_PAIRS:
        share = f"{b.rsplit('_', 1)[1]}%"
        head = {"Paired patients, end-to-end network": share, "Paired patients, RetinaHMF-Net": "none" if a == UNPAIRED_ONLY else share}
        rows.append((head, differences(r, "RetinaHMF-Net minus end-to-end network", "end-to-end training on few pairs", b, a=a, nll="NLL gain of RetinaHMF-Net")))
    return with_results(rows)


def start_table(r: Results) -> pd.DataFrame:
    """The conventional network from the encoders of stage 1, with the values of both methods of every comparison."""
    name = lambda n: next((START_NAMES[k] for k in STARTS if re.fullmatch(rf"start_{k}_\d+", n)), "End-to-end network from ImageNet weights" if "endtoend" in n else "RetinaHMF-Net")
    rows = []
    for family, a, b in START_PAIRS:
        cells = {}
        for t, label in TASKS.items():
            metric, (delta, p) = f"{label} {METRIC_NAMES[PRIMARY[t]]}", r.difference(family, b, t, a=a)
            if delta:
                cells |= {f"{metric}, first": r.cell(a, t, PRIMARY[t]), f"{metric}, second": r.cell(b, t, PRIMARY[t]), f"First minus second ({label})": delta, f"p, Holm ({label})": p}
        rows.append(({"Paired patients": f"{b.rsplit('_', 1)[1]}%", "First": name(a), "Second": name(b)}, cells))
    return with_results(rows)


def fewer_pairs_table(r: Results) -> pd.DataFrame:
    """RetinaHMF-Net against the other fusion methods, both with the same share of the paired training patients."""
    rows, family, words = [], "fusion methods, fewer pairs", "RetinaHMF-Net minus second"
    for _, b in FEWER_PAIRS:
        curve, share = re.fullmatch(r"efficiency_(\w+)_(\d+)", b).groups()
        rows.append(({"Paired patients": f"{share}%", "Second method": CURVE_NAMES[curve]},
                     differences(r, words, family, b, nll="NLL gain of RetinaHMF-Net") | {f"{words}, AUROC (DR)": r.difference(family, b, "dr", metric="auroc")[0]}))
    return with_results(rows)


def gain_table(r: Results) -> pd.DataFrame:
    """Each method with a share of the paired training patients against itself without any."""
    rows, family, words = [], "gain of the pairs", "With minus without pairs"
    for a, b in GAIN_OF_PAIRS:
        curve, share = re.fullmatch(r"efficiency_(\w+)_0", b)[1], re.search(r"efficiency_\w+_(\d+)", a)
        others = {"NLL gain with the pairs (DR)": "nll", f"{words}, AUROC (DR)": "auroc"}
        rows.append(({"Method": CURVE_NAMES[curve], "Paired patients": f"{share[1] if share else 100}%"},
                     differences(r, words, family, b, a=a) | {head: r.difference(family, b, "dr", a=a, metric=m)[0] for head, m in others.items()}))
    return with_results(rows)


def family_table(r: Results) -> pd.DataFrame:
    """Size of every family of tests, and in how many of its comparisons a difference remains after the correction."""
    if "p_holm" not in r.differences:
        return pd.DataFrame()
    tested = r.differences[r.differences["p_holm"].notna()]
    cell = lambda p: f"{(p < 0.05).sum()} of {len(p)}" if len(p) else ""
    return pd.DataFrame([
        {"Family": words, "Planned": planned} | {label: cell(tested.loc[(tested["family"] == family) & (tested["task"] == t), "p_holm"]) for t, label in TASKS.items()}
        for family, (words, planned) in FAMILIES.items() if (tested["family"] == family).any()
    ])


def external_table(cfg: dict, r: Results) -> pd.DataFrame:
    rows = []
    for s in cfg["evaluation"]["external_sets"]:
        for task in s["views"]:
            for n in (FULL, UNPAIRED_ONLY, SOURCES[0] if s["role"] == "fundus" else SOURCES[1]):
                size = r.row(n, task, "auroc", s["name"], population="all")
                if size is None:
                    continue
                rows.append({
                    "Test set": SET_NAMES.get(s["name"], s["name"]), "Task": VIEW_NAMES[s["views"][task]], "n": int(size["n"]), "Method": "No paired training eyes" if n == UNPAIRED_ONLY else r.name(n),
                    **{METRIC_NAMES[m]: r.cell(n, task, m, s["name"], population="all") for m in EXTERNAL_METRICS},
                })
    return pd.DataFrame(rows)


def encoder_table(cfg: dict, rows: pd.DataFrame) -> pd.DataFrame:
    """Stage-1 classifiers by test set, in the order of external_table."""
    if rows.empty:
        return rows
    views = {s["name"]: s["views"] for s in cfg["evaluation"]["external_sets"]}
    order = [(name, task) for name, tasks in views.items() for task in tasks]
    cells = rows.assign(cell=[interval(x) for _, x in rows.iterrows()], place=[order.index(key) for key in zip(rows["set"], rows["task"])])
    return pd.DataFrame([
        {"Test set": SET_NAMES.get(dataset, dataset), "Task": VIEW_NAMES[views[dataset][task]], "n": part["n"].iloc[0], "Encoder": backbone_name(backbone)}
        | {METRIC_NAMES[m]: part.loc[part["metric"] == m, "cell"].squeeze() if (part["metric"] == m).any() else "" for m in EXTERNAL_METRICS}
        for (dataset, task, backbone), part in cells.sort_values("place", kind="stable").groupby(["set", "task", "backbone"], sort=False)
    ])


def efficiency_table(r: Results) -> pd.DataFrame:
    rows = []
    for curve, (_, full) in CURVES.items():
        for task, label in TASKS.items():
            row = {"Method": CURVE_NAMES[curve], "Metric": f"{label} {METRIC_NAMES[PRIMARY[task]]}"}
            row |= {f"{round(100 * f)}% pairs": r.cell(f"efficiency_{curve}_{round(100 * f)}", task, PRIMARY[task]) for f in FRACTIONS}
            row["100% pairs"] = r.cell(full, task, PRIMARY[task])
            if any(v for k, v in row.items() if k.endswith("pairs")):
                rows.append(row)
    return pd.DataFrame(rows)


def cuts_table(r: Results) -> pd.DataFrame:
    """The curves for DR with both ways to choose the level."""
    rows = []
    for curve, (_, full) in CURVES.items():
        runs = {f"{round(100 * f)}% pairs": f"efficiency_{curve}_{round(100 * f)}" for f in FRACTIONS} | {"100% pairs": full}
        for rule, condition in (("Most probable", "complete"), ("Fitted cuts", LEVEL_CUTS)):
            cells = {share: r.cell(n, "dr", "qwk", condition=condition) for share, n in runs.items()}
            if any(cells.values()):
                rows.append({"Method": CURVE_NAMES[curve], "DR level": rule} | cells)
    return pd.DataFrame(rows)


def listed(words: list[str]) -> str:
    return ", ".join(words[:-1]) + ", and " + words[-1]


def patients_behind(cfg: dict) -> str:
    """How many paired patients each share of the curves means and how many of them teach the reliability, as the runs have stored it."""
    span = lambda numbers: " to ".join(str(n) for n in dict.fromkeys((min(numbers), max(numbers))))
    every, teachers = [], []
    for name in (*(f"efficiency_retinahmf_{round(100 * f)}" for f in FRACTIONS if f), FULL):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in (resolve(cfg["paths"]["results"]) / name).glob("seed*/fold*/training.json")]
        apart = [x["reliability"]["patients"]["paired"] for x in runs if x.get("reliability")]
        if not apart or len(apart) != len(runs):
            return ""
        teachers.append(span(apart))
        every.append(span([x["training_patients"]["paired"] + n for x, n in zip(runs, apart)]))
    shares = [f"{100 * f:.0f}" for f in FRACTIONS if f] + ["100"]
    return f". In every fold, {listed(shares)}% of the pairs are {listed(every)} patients, of whom {listed(teachers)} teach the reliability in the networks that have one"


def referral_differences(rows: pd.DataFrame) -> pd.DataFrame:
    """One row for each other network and answer, one column for each event of experiments.case_study."""
    if rows.empty:
        return rows
    return pd.DataFrame([
        {"Compared with": NAMES[other], "Answer": VALUES["task"][task]} | {COLUMNS[x["event"]]: change(x, 1) for _, x in part.iterrows()}
        for (other, task), part in rows.groupby(["b", "task"], sort=False)
    ]).fillna("")


def explanation_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The random order is the reference, so it has an area but no advantage."""
    if rows.empty:
        return rows
    name = "Advantage over random"
    shown = readable(rows.rename(columns={"better_than_random": "estimate", "modality": "patches"}), name)
    shown.loc[(rows["method"] == "random").to_numpy(), name] = ""
    return shown


def evidence_function_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean and range over the repetitions of experiments.evidence_function, one block of rows for each dataset."""
    if rows.empty:
        return rows
    datasets = [c.removesuffix("_auroc") for c in rows.columns if c.endswith("_auroc")]
    cell = lambda v: "" if v.isna().all() else f"{v.mean():.3f} ({v.min():.3f}-{v.max():.3f})"  # a softmax network has no reliability
    return pd.DataFrame([
        {"Images": SET_NAMES[d], "Evidence": name, "Steps": part["steps"].iloc[0]}
        | {title: cell(part[f"{d}_{m}"]) if f"{d}_{m}" in part else "" for m, title in HELD_OUT_METRICS.items()}
        for d in datasets for name, part in rows.groupby("evidence", sort=False)
    ])


def rule_table(r: Results, run: str, family: str, tasks: tuple[str, ...] = tuple(TASKS)) -> pd.DataFrame:
    rows, shown = [], {"complete": "Proposed rule"} | {f"rule_{k}": RULE_NAMES[k] for k in RULES}
    for condition, name in shown.items() if r.has(run) else ():
        row = {"Fusion rule": name}
        for t, label in ((t, TASKS[t]) for t in tasks):
            delta, p = r.difference(family, run, t, condition)
            row |= {f"{label} {METRIC_NAMES[PRIMARY[t]]}": r.cell(run, t, PRIMARY[t], condition=condition), f"Proposed minus row ({label})": delta,
                    f"p, Holm ({label})": p, f"{label} NLL": r.cell(run, t, "nll", condition=condition)}
            if len(tasks) == 1:  # with both tasks, the table is as wide as the page without this column
                row[f"NLL gain of the proposed rule ({label})"] = r.difference(family, run, t, condition, metric="nll")[0]
            row[f"{label} ECE"] = r.cell(run, t, "ece", condition=condition)
        rows.append(row)
    return pd.DataFrame(rows)


def latex(frame: pd.DataFrame, caption: str, label: str) -> str:
    r"""A document that uses these tables needs booktabs, adjustbox, longtable, array and two definitions:

    \newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
    \newcommand{\stacked}[2]{\begin{tabular}[t]{@{}l@{}}#1\\{\scriptsize #2}\end{tabular}}
    """
    # With three or more intervals in a row, each one goes below its value.
    stacked = sum(frame[c].map(lambda v: bool(INTERVAL.fullmatch(str(v)))).any() for c in frame.columns) >= 3
    long = len(frame) > (STACKED_ROWS if stacked else PAGE_ROWS) and label not in IN_TEXT

    signs = lambda text: RANGE.sub("--", MINUS.sub("$-$", text))

    def clean(value: object) -> str:
        text = "" if pd.isna(value) else str(value)
        if stacked and (parts := INTERVAL.fullmatch(text)):
            return rf"\stacked{{{signs(parts[1])}}}{{{signs(parts[2])}}}"
        for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("<", r"$<$"), (">", r"$>$")):
            text = text.replace(old, new)
        return signs(text)

    def two_lines(text: str, side: str, i: int) -> str:
        return rf"\begin{{tabular}}[{side}]{{@{{}}l@{{}}}}{clean(text[:i])}\\{clean(text[i + 1:])}\end{{tabular}}"

    def middle(text: str) -> int:
        """The space next to the middle, or 0."""
        return min((i for i, c in enumerate(text) if c == " "), key=lambda i: abs(i - len(text) / 2), default=0)

    def cell(value: object) -> str:
        """Rows with intervals have two lines, so a long name uses both and breaks after its first comma if both parts are short."""
        text = "" if pd.isna(value) else str(value)
        if not stacked or not LONG_CELL < len(text) <= LONG_TEXT or INTERVAL.fullmatch(text) or not middle(text):
            return clean(text)
        comma = text.find(", ") + 1
        return two_lines(text, "t", comma if comma and len(text) - comma <= LONG_CELL + 1 else middle(text))

    def widest(column: pd.Series) -> int:
        """Characters in the longest line of the cells."""
        parts = [INTERVAL.fullmatch(str(v)) if stacked else None for v in column]
        return max((max(len(p[1]), len(p[2])) if p else len(str(v)) for p, v in zip(parts, column)), default=0)

    # Columns with long text wrap, and so do the names of the columns in a crowded table if they are longer than every cell.
    # The box shrinks a table only if it is still wider than the page. Nothing shrinks a long table.
    longest = [max([len(str(c)), *(len(str(v)) for v in frame[c])]) for c in frame.columns]
    wide = sum(n > LONG_TEXT for n in longest)
    edge = "@{}" if label in IN_TEXT else ""  # a table of the text uses the whole width
    columns = edge + "".join("l" if n <= LONG_TEXT else rf"L{{{0.6 / wide:.2f}\textwidth}}" for n in longest) + edge
    below = [widest(frame[c]) for c in frame.columns]
    crowded = long or label in IN_TEXT or sum(max(len(str(c)), n) for c, n in zip(frame.columns, below)) > WIDE
    split = [crowded and LONG_NAME <= len(str(c)) > n and middle(str(c)) for c, n in zip(frame.columns, below)]
    head = " & ".join(two_lines(str(c), "b", i) if i else clean(c) for c, i in zip(frame.columns, split)) + r" \\"
    first = re.split("[.;] ", re.sub(r" \([^()]*\)", "", caption))[0]  # sentence without the remarks in brackets, for the list of tables
    title = rf"\caption[{{{clean(first)}}}]{{{clean(caption)}.}}"
    together = range(len(frame) - LAST_ROWS, len(frame) - 1) if long else ()  # no new page after these rows
    body = [" & ".join(cell(v) for v in row) + (r" \\*" if i in together else r" \\") + (rf" \addlinespace[{1 if long else 2}pt]" if stacked else "") for i, row in enumerate(frame.itertuples(index=False))]
    if long:
        return "\n".join([
            r"\clearpage", r"\begin{footnotesize}", r"\renewcommand{\arraystretch}{0.93}\setlength{\LTpre}{0pt}\setlength{\LTpost}{0pt}", r"\begin{longtable}{" + columns + "}", title, rf"\label{{tab:{label}}} \\", r"\toprule", head, r"\midrule",
            r"\endfirsthead", r"\caption[]{(continued).} \\", r"\toprule", head, r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot", *body,
            r"\end{longtable}", r"\end{footnotesize}", r"\clearpage", "",
        ])
    return "\n".join([
        r"\begin{table*}[tp]", r"\centering", title, rf"\label{{tab:{label}}}", r"\footnotesize" + (r"\setlength{\tabcolsep}{3pt}" if edge else ""),
        r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{" + columns + "}", r"\toprule",
        head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table*}", "",
    ])


def markdown(frame: pd.DataFrame) -> str:
    lines = [" | ".join(str(c) for c in frame.columns), "|".join(["---"] * frame.shape[1])]
    lines += [" | ".join("" if pd.isna(v) else str(v) for v in row) for row in frame.itertuples(index=False)]
    return "\n".join(f"| {line} |" if "---" not in line else f"|{line}|" for line in lines)


def main(cfg: dict) -> None:
    root = resolve(cfg["paths"]["results"]).parent
    folder = root / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    for old in (*folder.glob("[0-9]*.csv"), *folder.glob("[0-9]*.tex")):
        old.unlink()
    r = Results(root / "analysis")
    heads, repeats = [*SOURCES, *WEIGHTS, FULL, UNPAIRED_ONLY], max(r.seeds.values(), default=0)
    read = lambda name: pd.read_csv(root / name) if (root / name).exists() and (root / name).stat().st_size > 5 else pd.DataFrame()
    same_encoders = "All rows use the same encoders, which were trained on the unpaired datasets, so that only stage 3 changes"
    curve_encoders = f"All rows{' except the end-to-end network' if any(r.has(n) for n in (CURVES['endtoend'][1], *(b for _, b in FEW_PAIRS))) else ''} use the same encoders"
    calibration_note = "ECE, Brier score (summed over the classes), and NLL after the calibration, AURC and error AUROC before it. The last two columns show ECE and NLL before the calibration"
    if r.has("published_eyemost"):
        calibration_note += ", where the probabilities of EyeMoSt+ are close to each other by construction, because it applies a softmax to locations that its likelihoods pull to 0 and 1"
    all_patients = (f"Networks without a reliability, or with one that is learned with the evidence, learn from all training patients, whereas the others keep "
                    f"{100 * cfg['train']['reliability_share']:.0f}% of them for the reliability")
    not_calibrated = ". The network without paired training eyes has no temperature, and its DME threshold is 0.5" if r.has(UNPAIRED_ONLY) else ""
    no_temperature = ". The networks without paired training eyes have no temperature" if r.has(UNPAIRED_ONLY) else ""
    primary = f"the primary eyes ({eyes(r, 'dr')}for DR, {eyes(r, 'dme')}for DME)"
    conflict_note = "If the conflict scales the evidence, the agreement of both modalities multiplies the evidence instead of discounting the opinion"
    sets = {kind: listed([SET_NAMES.get(s["name"], s["name"]) for s in cfg["evaluation"]["external_sets"] if s["split"] == kind]) for kind in ("test", "external")}
    gain_note, primary_tests = "a positive NLL gain means a lower NLL", "The p-values belong to the QWK for DR and the AUROC for DME"
    unfinished = lambda pairs: r.short(n for pair in pairs for n in pair)
    same_task = "The rows for DR and DME count only the referral for the same task"
    classes = "OCT2017 is scored in four classes (normal, DME, CNV, drusen) and MMRDR in three (no DME, DME that spares the center, DME that involves it)"
    tables = {
        "02_datasets": (f"Records of every class in the datasets after the audit. Stage 1 counts its training and its validation images, and stage 3 uses at most {cfg['tokens']['max_unpaired']} of the listed images of each dataset. DR grades run from 0 (no DR) to 4 (PDR), 1-3 is NPDR without a grade, and n/a means that no patient IDs are published. The eyes of OCT-AND-EYE-FUNDUS are used in cross-validation, and DeepDRiD, OCTDL, and Duke are external tests", dataset_table(cfg)),
        "03_configuration": ("Size and training time of the components (wall-clock time on the laptop, with several runs of stage 3 at the same time)", configuration_table(cfg)),
        "03c_settings": ("Settings of RetinaHMF-Net", settings_table(cfg)),
        "03e_published": ("Settings of the reimplemented published models. Apart from the anchor of FOCUS, everything else, such as the encoders, the training images, the optimizer, the number of steps, and the calibration, is the same as for the other fusion methods. Except for the classes of EyeMoSt+, this also holds for the label loss", published_settings() if any(map(r.has, PUBLISHED)) else pd.DataFrame()),
        "03b_complexity": (f"Operations and GPU latency for one eye and one fused answer. The column Images counts the photograph and the B-scans, so that 2 stands for a photograph with one B-scan and 17 for a photograph with 16 B-scans. The parameters are all that a method trains after the encoders. Those of IMDR include its student and its estimators of the mutual information, which the answer from both images does not need. Those of FOCUS include {copied_parameters(cfg):.2f} million frozen ones that it copies from its anchor, and it also needs the two encoders of the anchor. The clock of the GPU changes with its load, so every latency was measured in five rounds, and the time of a round is the median of 100 calls. The table gives the median over the rounds and the fastest and slowest round", readable(read("analysis/complexity.csv"))),
        "03d_encoders": (f"Encoders of stage 1 on test sets with one modality, one trained model per row. The Duke volumes are left out, because stage 1 reads single B-scans. {classes}", encoder_table(cfg, read("analysis/encoders.csv"))),
        "04_all_methods": (f"All methods on the primary eyes, which have both images ({eyes(r, 'dr')}for DR, {eyes(r, 'dme')}for DME): means over {repeats} seeds, with the 95% confidence interval in the second line (bootstrap over the patients). {fusion_note(cfg, r)}{'. FOCUS also trains a network of its own from the pixels' if r.has('published_focus') else ''}. The single-modality rows see one type of image{not_calibrated}", both_tasks(r, [*SOURCES, *WEIGHTS, *GROUPS["fusion"], *PUBLISHED, *CONVENTIONAL, FULL, UNPAIRED_ONLY])),
        "04_dr_paired": (f"DR grading (no DR, NPDR, PDR) on the {eyes(r, 'dr')}primary eyes with a DR grade", performance(r, heads, "dr", ["qwk", "auroc", "macro_f1", "balanced_accuracy", "accuracy"])),
        "05_dme_paired": (f"DME detection on the {eyes(r, 'dme')}primary eyes{not_calibrated}", performance(r, heads, "dme", ["auroc", "auprc", "sensitivity", "specificity", "macro_f1"])),
        "05b_dme_diabetic": (f"DME detection among the {eyes(r, 'dme', 'diabetic')}primary eyes with DR{not_calibrated}", performance(r, heads, "dme", ["auroc", "auprc", "sensitivity", "specificity"], "diabetic")),
        "05g_wide_field_dr": (f"DR grading on the {eyes(r, 'dr', 'wide')}primary eyes with a wide-field photograph and a DR grade", performance(r, heads, "dr", ["qwk", "auroc", "macro_f1"], "wide")),
        "05h_wide_field_dme": (f"DME detection on the {eyes(r, 'dme', 'wide')}primary eyes with a wide-field photograph{not_calibrated}", performance(r, heads, "dme", ["auroc", "auprc", "macro_f1"], "wide")),
        "05i_wide_field_tests": (f"Main comparisons on the primary eyes with wide-field photographs (positive: the first method is better, also for the NLL){not_calibrated}", contrasts(r, "wide-field eyes")),
        "05e_modality": ("Full model against each single modality (positive: the first method is better, also for the NLL)", contrasts(r, "modality")),
        "05f_modality_diabetic": ("Full model against each single modality for DME among the primary eyes with DR (positive: the first method is better, also for the NLL)", contrasts(r, "modality, eyes with DR")),
        "05c_all_eyes_dr": (f"DR grading on all {eyes(r, 'dr', 'all')}paired eyes with a DR grade, where the acquisition shortcut and the larger share of eyes without DR can raise the values", performance(r, heads, "dr", ["qwk", "auroc", "macro_f1"], "all")),
        "05d_all_eyes_dme": (f"DME detection on all {eyes(r, 'dme', 'all')}paired eyes. The acquisition shortcut can raise the AUROC, whereas the smaller share of eyes with DME can lower the AUPRC", performance(r, heads, "dme", ["auroc", "auprc"], "all")),
        "06_fusion": (f"Fusion methods on {primary}; {gain_note}. {fusion_note(cfg, r)}", with_differences(r, "fusion", [FULL, *WEIGHTS, *GROUPS["fusion"], *CONVENTIONAL], nll=True)),
        "06b_published": (f"Published models on {primary}, reimplemented on the encoders of this study, next to RetinaHMF-Net and plain concatenation. All of them learn from the same patients, either all paired training patients or a tenth of them. The patients of a tenth change with the seed and the fold but are the same for every method, and RetinaHMF-Net keeps a quarter of its patients for its reliability. The standard deviation (SD) over {repeats} seeds includes this choice. The six checks belong to no family of tests: EyeMoSt+ with {3 * cfg['train']['steps']} instead of {cfg['train']['steps']} steps (longer), with a ranking loss that is summed over a batch as in the released code (with both numbers of steps), and without this loss, IMDR without its bound on the mutual information, and EDRL without the Jensen-Shannon divergence between its answers, which its released code switches off", published_table(r)),
        "06c_published_differences": (f"RetinaHMF-Net against the reimplemented published models on {primary}; {gain_note}. These comparisons were added when the results of all other methods were known. The tests were fixed before any test result of the published models was read, and the settings of each model before its own results were read. The joint p-values come from a Holm correction of these four comparisons together with the {len([*WEIGHTS, *GROUPS['fusion'], *CONVENTIONAL])} comparisons with other fusion methods, which was planned as a check. The prior of the calibration costs EyeMoSt+ a little in the NLL", with_differences(r, "published models", [FULL, *PUBLISHED], nll=True, joint=True) if any(map(r.has, PUBLISHED)) else pd.DataFrame()),
        "06d_published_tests": (f"Further comparisons with the reimplemented published models (positive: the first method is better): RetinaHMF-Net with a tenth of the paired patients, plain concatenation, the better image of each task, and missing or degraded images. {primary_tests}", published_tests_table(r)),
        "07_ablation": (f"Ablation of the components on {primary}: means over {repeats} seeds and differences, RetinaHMF-Net minus row, with 95% confidence intervals below, and p-values after the correction of Holm. {same_encoders}. Without HSL, a network sees no unpaired image in stage 3 and scores only the label set, whereas the networks on pairs only in the other tables keep all partitions. {all_patients}", with_differences(r, "ablation", [FULL, *GROUPS["ablation"]])),
        "07b_mechanisms": (f"Single design decisions on {primary}. {all_patients}. {conflict_note}", with_differences(r, "mechanism", [FULL, *GROUPS["mechanism"]])),
        "07d_evidence_function": ("Evidence function, length of the training, and a reliability that is learned with the evidence instead of afterward on patients of its own, compared on unpaired training images that were held out, by patient where patient IDs are published: mean and range of three repetitions", evidence_function_table(read("analysis/evidence_function.csv"))),
        "07e_ablation_nll": (f"Macro F1-score and NLL of the variants in the ablation study on {primary}. A positive gain means that RetinaHMF-Net is better, with a higher macro F1-score or a lower NLL", ablation_details(r)),
        "07c_balancing": (f"Task balancing and single-task models on {primary}. {same_encoders}", with_differences(r, "balancing", [FULL, *GROUPS["balancing"]])),
        "08_robustness_dr": ("DR grading (QWK) with missing or degraded images. Without paired training eyes, OCT alone holds no evidence for DR, so that every eye receives the same answer and the QWK is 0. An empty cell means that the model has no input", robustness_table(r, "dr")),
        "08b_robustness_dme": ("DME detection (AUROC) with missing or degraded images. An empty cell means that the model has no input", robustness_table(r, "dme")),
        "08c_robustness_tests": ("Differences in the primary metrics with missing or degraded images, tested after the values were known. Holm's correction acts inside the comparisons of RetinaHMF-Net with other fusion methods in one situation, inside the four rows on networks with and without the training on answers from single images, and inside the last four rows, which separate the distillation from the labels of these answers", situation_table(r)),
        "09_external": (f"Test sets with one modality, mean over the models of all folds and seeds with the 95% confidence interval below. {sets['test']} share their dataset with training images, unlike {sets['external']}. {classes}", external_table(cfg, r)),
        "10_calibration_dr": (f"Calibration and selective prediction, DR. {calibration_note}{no_temperature}", calibration_table(r, "dr")),
        "10b_calibration_dme": (f"Calibration and selective prediction, DME. {calibration_note}. An error is a wrong most likely class, not a wrong decision at the DME threshold{no_temperature}", calibration_table(r, "dme")),
        "11_efficiency": (f"Performance against the share of paired training patients, before the calibration. {curve_encoders}{patients_behind(cfg)}{r.short(ON_THE_CURVES)}", efficiency_table(r)),
        "11b_level_cuts": (f"DR grading (QWK) with two ways to choose the level, the most probable one, as in the main results, or two cuts on the expected level, which are fitted on the validation eyes of each fold (exploratory; if several pairs of cuts are equally good, their mean is taken, and the intervals treat the fitted cuts as fixed){r.short(ON_THE_CURVES)}", cuts_table(r)),
        "11c_level_cuts_tests": ("Training without paired eyes if the DR level comes from the fitted cuts (exploratory; positive: the first method is better)", pd.concat([contrasts(r, f) for f in DR_ONLY])),
        "11d_fewer_pairs": (f"RetinaHMF-Net against other fusion methods that learn from the same share of the paired patients (positive: RetinaHMF-Net is better; {gain_note}), tested after the values were known. {primary_tests}{unfinished(FEWER_PAIRS)}", fewer_pairs_table(r)),
        "11e_gain_of_pairs": (f"Each fusion method with a share of the paired patients against its own training without paired eyes (positive: the pairs help; {gain_note}), tested after the values were known. {primary_tests}{no_temperature}{unfinished(GAIN_OF_PAIRS)}", gain_table(r)),
        "12_rules": ("Fusion rules on the same network, which was trained with the proposed rule. The first six alternatives combine the complete evidence of each modality, without synergistic evidence and conflict discount. " + conflict_note, rule_table(r, FULL, "fusion rule, same weights")),
        "12b_rules_no_pairs": ("Fusion rules for DME on the network that was trained without paired eyes. Its DR answer is that of the photograph under every rule, and the first six alternatives have no conflict discount. " + conflict_note + ". A positive NLL gain means a lower NLL", rule_table(r, UNPAIRED_ONLY, "fusion rule, no paired eyes", ("dme",))),
        "13_unpaired_vs_paired": ("Training without paired eyes against other training data (positive: the first method is better, also for the NLL). Only the second methods have a temperature and a DME threshold from the validation fold, which matters for the DME macro F1 and for the NLL. The rows on the uncalibrated NLL show the difference before any temperature", pd.concat([contrasts(r, f) for f in ("unpaired against paired training", "before the calibration")])),
        "13c_unpaired_one_image": ("Both images against one image of the same eye for DME, in the network trained without paired eyes (positive: both images are better, also for the NLL)", contrasts(r, "one image, no paired eyes")),
        "13b_pairing": ("Full model against training with hidden pairing and with pairs of the primary population only (positive: the first method is better, also for the NLL)", contrasts(r, "which pairs matter")),
        "13d_unpaired_images": (f"RetinaHMF-Net with the unpaired images in stage 3 against networks that learn from the same pairs only ({gain_note}), tested after the first values were known. {primary_tests}. All rows use the encoders that were trained on the unpaired images{unfinished(UNPAIRED_IMAGES)}", unpaired_images_table(r)),
        "13e_end_to_end": (f"RetinaHMF-Net with the unpaired images against a conventional network, the concatenation of both encoders, which starts from ImageNet weights and learns end to end from a share of the paired patients alone (positive: RetinaHMF-Net is better; {gain_note}). The comparison was planned after the first results of this network with all paired patients and before any result with fewer. {primary_tests}{no_temperature}{unfinished(FEW_PAIRS)}", few_pairs_table(r)),
        "13f_retinal_start": (f"The conventional network from the encoders that stage 1 trained on the unpaired images instead of ImageNet weights (positive: the first method is better). It learns from the same share of the paired patients alone, end to end or with frozen encoders. The runs and both families of tests were fixed when all other results were known, but before any of these networks was trained. {primary_tests}", start_table(r)),
        "14_reliability": ("AUROC with which a low reliability or a low confidence finds the wrong answers of each single modality, and the difference between both. This difference was added after both values were known", readable(read("analysis/reliability.csv"))),
        "14b_evidence": ("Share of the fused evidence by source, as means over the eyes (a description of the model, not a cause). The conflict is 1 minus the agreement of both images", readable(read("analysis/evidence.csv"))),
        "14d_discount": ("What the discount by the learned reliability does to the answers from one image: NLL before the calibration with the discount and after it was undone (positive: the discount lowers the NLL). With two images, the reliability also weighs one image against the other, which this table cannot show. This analysis was added after the main results were known", readable(read("analysis/discount.csv"), "Gain by the discount")),
        "14c_explanations": ("Faithfulness of the explanations for the answer from both images, networks of one seed. The curve is the probability of the predicted class against the share of the patches that were blurred (deletion, a small area is good) or restored (insertion, a large area is good) in the order of the explanation, and a positive advantage means that the explanation is better than a random order", explanation_table(read("explainability/faithfulness.csv"))),
        "15_out_of_scope": ("AUROC with which a high uncertainty before the calibration or a low predicted quality separates images outside the scope from test images of the same dataset. The uncertainty of the two single-modality models is the entropy of their answers. The third cue is a difference between two AUROC values, namely that of the single-modality model for the same kind of image minus that of the uncertainty of the method in the row. This difference and all intervals of this table were added after the values were known", readable(read("analysis/ood.csv"))),
        "16_tests": ("DeLong and McNemar tests on one eye of each patient, with the mean probability over the seeds and without a correction of the p-values", readable(read("analysis/tests.csv"))),
        "16b_test_families": ("Families of comparisons, inside which the correction of Holm acts, separately for DR and DME: comparisons with a corrected p-value below 0.05 and size of the family, and whether the family was planned before its values were known. The differences in the NLL before the calibration, between the NLL with and without the discount, in the gain by the longer training, in the AUROC of two cues (for wrong answers and for images outside the scope), and in the counts of the case study were added afterward, are not tested, and belong to no family" + r.short(ON_THE_CURVES), family_table(r)),
        "18_field_match": ("Central part of the wide-field photographs at the scale of the training photographs against the whole photographs, on all primary eyes (difference: central minus whole; " + gain_note + " with the central part)", twin_table(r, "field match", FIELD_PAIRS, ("central", "whole"), usual=0)),
        "19_choices": ("Main results under other decisions of the analysis, without intervals. The last column takes the DR level from two cuts that are fitted on the validation eyes and DME from a threshold of 0.5 on the probabilities before the calibration. An empty cell means that a decision does not concern the metric", choices_table(read("analysis/choices.csv"))),
        "20_training_length": (f"Longer joint training, {3 * cfg['train']['steps']} instead of {cfg['train']['steps']} steps, on the primary eyes (difference: longer minus usual; {gain_note} after the longer training)", twin_table(r, "training length", LENGTH_PAIRS, ("longer", "usual"), usual=1)),
        "20b_longer_without_pairs": (f"Training without paired eyes with {3 * cfg['train']['steps']} steps against the full model with as many and with {cfg['train']['steps']} steps (positive: the first method is better, also for the NLL), tested after the values were known. The last rows compare what the longer training adds without and with paired training eyes, and the difference is also the amount by which the longer training reduces the loss that results from training without paired eyes", pd.concat([contrasts(r, f) for f in ("longer training without pairs", "gain by longer training")])),
        "21_referral": (f"Case study: eyes that are referred, wrong, or both, as means over the seeds. An eye needs a reader if at least one of its two answers is referred, and the reader then checks both. {same_task}", readable(read("analysis/case_counts.csv"), digits=1)),
        "21b_referral_differences": (f"Case study: number of eyes under RetinaHMF-Net minus number of eyes under another network, with the 95% confidence interval of a bootstrap over the patients. {same_task}. These differences were added after the counts were known", referral_differences(read("analysis/case_differences.csv"))),
        "17_shortcuts": ("Diagnosis predicted from acquisition marks alone, and the kind of camera of healthy primary eyes predicted from the background or the tones of the images (AUROC with 95% interval from 200 bootstrap replicates of the patients). Random forests with 100 trees are tested in five-fold cross-validation by patient on at most 1000 random images of each dataset, and only the kind of camera, which has two values, ranks the eyes without a forest. The background of a photograph is described by the mean brightness and the share of bright pixels outside of 97% of the radius and by the share of dark pixels inside, that of a B-scan by the mean and the standard deviation of the upper and the lower 7% of its rows, the share of black pixels in the upper ones, and the 5th percentile of all gray values, and the tones by the mean and the standard deviation of every color channel", readable(read("audit/shortcuts.csv"), digits=2)),
    }
    pages = ["# Result tables", ""]
    for name, (caption, frame) in tables.items():
        if frame.empty:
            continue
        frame.to_csv(folder / f"{name}.csv", index=False, encoding="utf-8-sig")
        (folder / f"{name}.tex").write_text(latex(frame, caption, name), encoding="utf-8")
        pages += [f"## {name.split('_')[0].lstrip('0')}. {caption}", "", markdown(frame), ""]
    (folder / "tables.md").write_text("\n".join(pages), encoding="utf-8")
    print(f"wrote {sum(not f.empty for _, f in tables.values())} tables to {folder}")


if __name__ == "__main__":
    main(config_from_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))[1])
