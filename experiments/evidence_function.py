"""Two settings of the network, compared on unpaired training images only.

    python -I run.py experiments.evidence_function

How should a logit become evidence, and should the reliability be learned with the evidence from all
patients, or afterwards from patients of its own? A quarter of the patients in the split "fuse" is
taken out of the training and gives the scores. No paired eye and no test image is scored. The
networks are trained as in the study, also on the paired training eyes of a fold. The softmax network
without evidence shows what the same images allow, and the runs with three times the steps show
whether the unpaired images are learned to the end.
Writes results/analysis/evidence_function.csv.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from evaluation.metrics import auroc, negative_log_likelihood, quadratic_kappa
from experiments.run_experiments import FAIR
from losses.label_space import VIEWS, aggregate
from models.build import build_model
from training.engine import fit, predict
from training.retina_dataset import RetinaStore, TokenSource
from utils.common import get_device, seed_everything
from utils.config import apply_overrides, config_from_args, resolve

VARIANTS: dict[str, tuple[dict, int]] = {  # name: (overrides, multiple of the usual number of steps)
    "Exponential": ({"model.evidence": "exp"}, 1),
    "Exponential, three times the steps": ({"model.evidence": "exp"}, 3),
    "Softplus": ({"model.evidence": "softplus"}, 1),
    "Softplus, three times the steps": ({"model.evidence": "softplus"}, 3),
    "Exponential, reliability learned with the evidence": ({"train.reliability_share": 0.0}, 1),
    "No evidence (softmax)": (FAIR | {"model.fusion": "average"}, 1),
    "No evidence (softmax), three times the steps": (FAIR | {"model.fusion": "average"}, 3),
}
SETS = (("ddr", "dr", "dr_five"), ("kermany", "dme", "oct_four"), ("mmrdr_oct", "dme", "dme_centre"))


class HeldOutTokens(TokenSource):
    """Tokens of the unpaired training images; ``held`` lists the rows that only give the scores."""

    def __init__(self, cfg: dict, device: torch.device, store: RetinaStore, share: float = 0.25, seed: int = 123) -> None:
        super().__init__(cfg, device)
        for info in self.table.values():  # training images have no clean view, so their first augmented one is scored
            info["clean"] = np.where(info["clean"] >= 0, info["clean"], info["train"])
        held = []
        for role in ("fundus", "oct"):
            rows = super().unpaired_rows(store, role)
            patients = np.random.default_rng(seed).permutation(np.unique(store.patient[rows]))
            held.append(rows[np.isin(store.patient[rows], patients[: round(share * len(patients))])])
        self.held = np.concatenate(held)

    def unpaired_rows(self, store: RetinaStore, role: str) -> np.ndarray:
        rows = super().unpaired_rows(store, role)
        return rows[~np.isin(rows, self.held)]


def scores(model: torch.nn.Module, store: RetinaStore, source: HeldOutTokens, sets: tuple, discounts: bool = True) -> dict[str, float]:
    out, dataset = {}, store.table["dataset"].to_numpy()
    for name, task, view in sets:
        rows = source.held[dataset[source.held] == name]
        answer, y = predict(model, store, rows, source), store.view(task, VIEWS[view])[rows]
        prob, trust = aggregate(answer[f"{task}_prob"], VIEWS[view])[y >= 0], answer[f"{task}_reliability"].max(1)[y >= 0]  # 0 for the absent modality
        y = y[y >= 0]
        if task == "dr":
            out[f"{name}_qwk"] = quadratic_kappa(prob.argmax(1), y, prob.shape[1])
        out |= {f"{name}_auroc": auroc(prob, y), f"{name}_nll": negative_log_likelihood(prob, y),
                f"{name}_accuracy": float((prob.argmax(1) == y).mean()), f"{name}_reliability": float(trust.mean()) if discounts else np.nan}
    return out


def compare(cfg: dict, store: RetinaStore, source: HeldOutTokens, runs: int, sets: tuple = SETS) -> pd.DataFrame:
    rows = []
    for run in range(runs):  # fold and seed change together
        store.use_fold(run, cfg["data"]["folds"])
        for name, (overrides, factor) in VARIANTS.items():
            steps = factor * cfg["train"]["steps"]
            one = apply_overrides(cfg, {"seed": run, "train.steps": steps, "train.validate_every": steps} | overrides)
            seed_everything(run)
            model, _ = fit(one, store, build_model(one, source.dims), source, log=lambda _: None)
            rows.append({"evidence": name, "steps": steps, "run": run} | scores(model, store, source, sets, one["model"]["fusion"] == "evidence"))
            print("  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in rows[-1].items()), flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=3, help="repetitions, each with its own fold and seed")
    args, config = config_from_args(parser)
    data = RetinaStore(config)
    table = compare(config, data, HeldOutTokens(config, get_device(), data), args.runs)
    folder = resolve(config["paths"]["results"]).parent / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "evidence_function.csv", index=False)
