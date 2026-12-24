"""Stage 1: train one encoder on the native labels of its unpaired datasets.

    python -I run.py training.pretrain --modality fundus
    python -I run.py training.pretrain --modality oct
    python -I run.py training.pretrain --modality fundus --name fundus_resnet50 --set model.fundus_backbone=resnet50.a1_in1k

Paired eyes are never used here, which keeps the paired-data experiment free of
leakage. All fusion methods start from the same stage-1 weights. ``--name`` keeps the
files of a backbone comparison apart from the encoder that the later stages load.
"""
from __future__ import annotations

import argparse
import copy
import math
import time

import numpy as np
import torch
from torch import nn

from evaluation.metrics import full_report
from losses.evidential_loss import masked_mean, partition_nll_softmax
from losses.label_space import SPACES, VIEWS, aggregate
from models.build import build_encoder
from models.encoders import ImageEncoder
from training.engine import WeightAverage, autocast, parameter_groups, primary_metric
from training.retina_dataset import MODALITIES, BalancedBatches, PixelSource, RetinaStore
from utils.common import cosine_schedule, get_device, seed_everything, write_json
from utils.config import config_from_args, resolve

TASKS = {"fundus": ("dr", "dme"), "oct": ("dme",)}
# Reporting views per modality; model selection averages the primary metric over the "select" views.
SELECT = {"fundus": (("dr", "dr_five"),), "oct": (("dme", "oct_four"), ("dme", "dme_binary"))}
REPORT = {"fundus": (("dr", "dr_five"), ("dr", "dr_three"), ("dme", "dme_binary")), "oct": SELECT["oct"] + (("dme", "dme_centre"),)}


class UnimodalClassifier(nn.Module):
    """Backbone, global average pooling and one linear head per task."""

    def __init__(self, encoder: ImageEncoder, tasks: tuple[str, ...], dropout: float = 0.2) -> None:
        super().__init__()
        self.encoder = encoder
        self.norm = nn.LayerNorm(encoder.dim)
        self.dropout = nn.Dropout(dropout)
        self.heads = nn.ModuleDict({t: nn.Linear(encoder.dim, SPACES[t].num_classes) for t in tasks})

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.dropout(self.norm(self.encoder(x).mean(1)))
        return {t: head(h).float().softmax(-1) for t, head in self.heads.items()}


def _images(batch: dict, modality: str) -> torch.Tensor:
    return batch["fundus"] if modality == "fundus" else batch["oct"][:, 0]


@torch.no_grad()
def predict(model: UnimodalClassifier, store: RetinaStore, rows: np.ndarray, source: PixelSource, modality: str, batch: int) -> dict:
    model.eval()
    parts: dict[str, list] = {t: [] for t in model.heads}
    for chunk in np.array_split(rows, max(1, math.ceil(len(rows) / batch))):
        data = store.batch(chunk, source, modalities=(modality,))
        with autocast(source.device):
            out = model(_images(data, modality))
        for t, prob in out.items():
            parts[t].append(prob.cpu().numpy())
    return {t: np.concatenate(p) for t, p in parts.items()}


def selection_score(prob: dict, store: RetinaStore, rows: np.ndarray, modality: str) -> dict[str, float]:
    out = {}
    for task, name in SELECT[modality]:
        y = store.view(task, VIEWS[name])[rows]
        known = y >= 0
        if len(np.unique(y[known])) > 1:
            metric, value = primary_metric(task, aggregate(prob[task], VIEWS[name])[known], y[known])
            out[f"{name}_{metric}"] = value
    return out | {"score": float(np.mean(list(out.values()))) if out else 0.0}


def test_report(prob: dict, store: RetinaStore, rows: np.ndarray, modality: str) -> dict:
    """Metrics per held-out dataset for the log and results/stage1_<name>.json; the paper uses experiments.analyse.encoder_tests."""
    report = {}
    datasets = store.table["dataset"].to_numpy()[rows]
    for dataset in np.unique(datasets):
        here = datasets == dataset
        for task, name in REPORT[modality]:
            y = store.view(task, VIEWS[name])[rows]
            keep = here & (y >= 0)
            if len(np.unique(y[keep])) > 1:
                p = aggregate(prob[task][keep], VIEWS[name])
                report[f"{dataset}/{name}"] = {"n": int(keep.sum())} | full_report(p, y[keep], 1 - p.max(1))
    return report


def pretrain(cfg: dict, modality: str, store: RetinaStore | None = None, log=print, name: str | None = None) -> dict:
    p, d, m, seed = cfg["pretrain"][modality], cfg["data"], cfg["model"], cfg["seed"]
    seed_everything(seed)
    device = get_device()
    store = store or RetinaStore(cfg)
    source = PixelSource(cfg, device, seed)
    tasks, name = TASKS[modality], name or modality
    model = UnimodalClassifier(build_encoder(cfg, modality, m["pretrained"]), tasks).to(device, memory_format=torch.channels_last)
    train_rows, val_rows = store.select(modality, "train"), store.select(modality, "val")
    sampler = iter(BalancedBatches(train_rows, store.label_code, p["batch"], d["balance_power"], seed))
    optimizer = torch.optim.AdamW(
        parameter_groups(model, p["lr"], 10 * p["lr"], cfg["train"]["weight_decay"]), fused=device.type == "cuda"
    )
    base_lr = [g["lr"] for g in optimizer.param_groups]
    average = WeightAverage(model, p["ema"])
    rng = np.random.default_rng(seed)

    log(f"stage 1 {name}: {len(train_rows)} training and {len(val_rows)} validation rows, {p['steps']} steps of {p['batch']}")
    best, best_state, history, running, started = -math.inf, None, [], torch.zeros((), device=device), time.time()
    for step in range(p["steps"]):
        model.train()
        scale = cosine_schedule(step, p["steps"], p["steps"] // 20)
        for group, lr in zip(optimizer.param_groups, base_lr):
            group["lr"] = lr * scale
        batch = store.batch(next(sampler), source, rng, modalities=(modality,))
        with autocast(device):
            out = model(_images(batch, modality))
        loss = sum(masked_mean(*partition_nll_softmax(out[t], batch[t], SPACES[t], batch[f"{t}_scheme"])) for t in tasks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        average.update()
        running += loss.detach()

        if (step + 1) % p["validate_every"] == 0 or step + 1 == p["steps"]:
            window = (step % p["validate_every"]) + 1
            scores = selection_score(predict(average.model, store, val_rows, source, modality, d["batch_eval"]), store, val_rows, modality)
            history.append({"step": step + 1, "loss": float(running) / window, "minutes": (time.time() - started) / 60, **scores})
            log("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in history[-1].items()))
            running.zero_()
            if scores["score"] > best:
                best, best_state = scores["score"], copy.deepcopy(average.model.state_dict())

    average.model.load_state_dict(best_state)
    folder, results = resolve(cfg["paths"]["checkpoints"]), resolve(cfg["paths"]["results"]).parent
    folder.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    encoder_state = {k: v.cpu() for k, v in average.model.encoder.backbone.state_dict().items()}
    torch.save({"backbone": encoder_state, "score": best}, folder / f"pretrain_{name}.pt")
    test_rows = np.concatenate([store.select(modality, s) for s in ("test", "external")])
    test = {}
    if len(test_rows):
        prob = predict(average.model, store, test_rows, source, modality, d["batch_eval"])
        test = test_report(prob, store, test_rows, modality)
        labels = {f"{t}_labels": store.labels[t][test_rows] for t in tasks}
        np.savez_compressed(
            results / f"stage1_{name}.npz", dataset=store.table["dataset"].to_numpy(str)[test_rows], patient=store.patient[test_rows],
            fundus_path=store.table["fundus_path"].to_numpy(str)[test_rows], oct_paths=store.table["oct_paths"].to_numpy(str)[test_rows],
            **{f"{t}_prob": prob[t] for t in tasks}, **labels,
        )
    info = {
        "backbone": m[f"{modality}_backbone"], "parameters_m": sum(x.numel() for x in model.encoder.parameters()) / 1e6,
        "history": history, "best": best, "seconds": time.time() - started, "train_rows": len(train_rows), "test": test,
    }
    write_json(results / f"stage1_{name}.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modality", choices=MODALITIES, required=True)
    parser.add_argument("--name", help="name of the checkpoint and result files, default: the modality")
    args, config = config_from_args(parser)
    result = pretrain(config, args.modality, log=lambda text: print(text, flush=True), name=args.name)
    for key, values in result["test"].items():
        print(key, {k: round(v, 3) for k, v in values.items() if k in ("n", "accuracy", "macro_f1", "qwk", "auroc")})
