"""Training loop, model selection and prediction for the fusion stage."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from evaluation.metrics import auroc, quadratic_kappa
from losses.label_space import SPACES, VIEWS, aggregate
from training.gradient_balancing import TaskBalancer
from training.objective import Objective
from training.recorded_step import Backlog, RecordedStep
from training.retina_dataset import COMPLETE, MODALITIES, BalancedBatches, Condition, RetinaStore, concat_batches
from utils.common import cosine_schedule


def autocast(device: torch.device, enabled: bool = True):
    """Half precision pays off for the image encoders only; the small fusion network runs faster without."""
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


def parameter_groups(model: nn.Module, lr_encoder: float, lr_head: float, weight_decay: float) -> list[dict]:
    """Small learning rate for backbones, larger for new modules, no decay on norms and biases."""
    groups: dict[tuple[bool, bool], list] = {}
    for name, p in model.named_parameters():
        if p.requires_grad:
            groups.setdefault(("encoder.backbone" in name, p.ndim > 1), []).append(p)
    return [
        {"params": params, "lr": lr_encoder if backbone else lr_head, "weight_decay": weight_decay if decay else 0.0}
        for (backbone, decay), params in groups.items()
    ]


class WeightAverage:
    """Exponential moving average of the weights, used for validation and testing."""

    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.updates = 0
        self.target, self.source = (
            [x for x in m.state_dict().values() if x.dtype.is_floating_point] for m in (self.model, model)
        )

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(self.target, self.source, 1 - decay)


def patient_fraction(store: RetinaStore, rows: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    """Keep a random fraction of the patients; smaller fractions are subsets of larger ones."""
    if fraction >= 1.0:
        return rows
    patients = np.random.default_rng(seed).permutation(np.unique(store.patient[rows]))
    return rows[np.isin(store.patient[rows], patients[: round(fraction * len(patients))])]


def reliability_share(cfg: dict) -> float:
    """Part of the training patients that only teaches the reliability; a network without one learns from all of them."""
    return cfg["train"]["reliability_share"] if cfg["model"]["fusion"] == "evidence" and cfg["model"]["reliability"] else 0.0


def in_patient_share(store: RetinaStore, rows: np.ndarray, share: float, seed: int) -> np.ndarray:
    """Flags of the rows that belong to a random share of the patients of every dataset."""
    dataset, patient, picked = store.table["dataset"].to_numpy()[rows], store.patient[rows], []
    rank = np.random.default_rng([seed, 1]).random(store.patient.max() + 1)  # belongs to the patient, so all configurations choose alike
    for name in np.unique(dataset):
        patients = np.unique(patient[dataset == name])
        picked += patients[np.argsort(rank[patients])][: round(share * len(patients))].tolist()
    return np.isin(patient, picked)


@dataclass
class Stream:
    """One part of every training batch: which rows it draws and which images of them are shown."""

    name: str
    sampler: BalancedBatches
    modalities: tuple[str, ...]
    weight: float = 1.0  # of a label in the loss

    @property
    def rows(self) -> np.ndarray:
        return self.sampler.rows


def make_streams(cfg: dict, store: RetinaStore, source, seed: int, reliability: bool = False) -> list[Stream]:
    """Streams that train the network or, with ``reliability``, those of the patients who only teach the reliability."""
    d, t, shown, share = cfg["data"], cfg["train"], tuple(cfg["data"]["modalities"]), reliability_share(cfg)
    paired = store.select("paired", "train")
    paired = patient_fraction(store, paired[store.primary[paired]] if t["primary_pairs_only"] else paired, t["paired_fraction"], seed)
    if t["pairing"]:
        parts = [("paired", paired, d["batch_paired"], shown, 1.0)]
    else:  # the same images and labels, but the model never learns which two belong to one eye; they share the weight of its label
        parts = [(f"separate_{m}", paired, d["batch_paired"], (m,), 1.0 / len(shown)) for m in shown]
    if t["unpaired"]:
        parts += [(role, source.unpaired_rows(store, role), d[f"batch_{role}"], (role,), 1.0) for role in shown]
    if share:
        parts = [(name, rows[in_patient_share(store, rows, share, seed) == reliability], *rest) for name, rows, *rest in parts]
    streams = [
        Stream(name, BalancedBatches(rows, store.label_code, size, d["balance_power"], seed + i), modalities, weight)
        for i, (name, rows, size, modalities, weight) in enumerate(parts) if len(rows) > 0 and size > 0
    ]
    if not streams:
        raise RuntimeError("no training rows: check train.paired_fraction, train.unpaired and the manifest")
    return streams


def supervised_modalities(
    store: RetinaStore, streams: list[Stream], tasks: tuple[str, ...], exact_only: bool = False
) -> dict[str, tuple[bool, bool, bool]]:
    """Per task: did fundus, OCT, and both in one eye ever occur with a label that the loss scores?"""
    support = {}
    for task in tasks:
        flags = np.zeros(3, dtype=bool)
        for s in streams:
            seen = store.has_image[s.rows] & np.array([m in s.modalities for m in MODALITIES])
            label_set = store.labels[task][s.rows]
            labelled = label_set.sum(1) == 1 if exact_only else label_set.min(1) == 0
            flags |= (np.column_stack([seen, seen.all(1)]) & labelled[:, None]).any(0)
        support[task] = tuple(bool(f) for f in flags)
    return support


def fit(cfg: dict, store: RetinaStore, model: nn.Module, source, log=print) -> tuple[nn.Module, dict]:
    t, d, seed, device = cfg["train"], cfg["data"], cfg["seed"], source.device
    tasks, modalities = tuple(cfg["model"]["tasks"]), tuple(d["modalities"])
    streams = make_streams(cfg, store, source, seed)
    model.support.set(supervised_modalities(store, streams, tasks, exact_only=t["partitions"] == "finest"))
    model.to(device, memory_format=torch.channels_last)
    if reliability_share(cfg):
        model.fusion.discount = False  # every image is trusted fully until the reliability has been learned

    objective = Objective(cfg, tasks)
    balancer = TaskBalancer(tasks, t["balance"]).to(device)
    groups = parameter_groups(model, t["lr_encoder"], t["lr_head"], t["weight_decay"])
    if balancer.log_var.requires_grad:
        groups.append({"params": [balancer.log_var], "lr": balancer.LOG_VAR_LR, "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups, fused=device.type == "cuda")
    base_lr = [g["lr"] for g in optimizer.param_groups]
    average = WeightAverage(model, t["ema"])
    draws = [(iter(s.sampler), s) for s in streams]
    rng = np.random.default_rng(seed)
    val_rows = store.validation_rows()
    forward_backward = lambda batch: train_step(model, objective, balancer, batch, batch["progress"], source)
    if can_record(cfg, source) and not balancer.separates_tasks:
        forward_backward = RecordedStep(forward_backward, [p for g in optimizer.param_groups for p in g["params"]])

    history, best, best_state, sums, norms, backlog, started = [], -math.inf, None, {}, [], Backlog(device), time.time()
    for step in range(t["steps"]):
        model.train()
        scale = cosine_schedule(step, t["steps"], t["warmup_steps"])
        for group, lr in zip(optimizer.param_groups, base_lr):
            group["lr"] = lr * scale
        logs = forward_backward(next_batch(draws, store, source, rng, step / t["steps"]))
        norms.append(nn.utils.clip_grad_norm_(model.parameters(), t["clip"]))
        optimizer.step()
        average.update()
        optimizer.zero_grad(set_to_none=True)
        for key, value in logs.items():
            sums[key] = sums.get(key, 0) + value
        backlog.wait()

        if (step + 1) % t["validate_every"] == 0 or step + 1 == t["steps"]:
            window = (step % t["validate_every"]) + 1
            if not torch.stack(norms).isfinite().all():  # not looked at in every step, because each look waits for the GPU
                raise FloatingPointError(f"a gradient was not finite in one of the {window} steps before step {step + 1}")
            row = {"step": step + 1} | {k: float(v) / window for k, v in sums.items()}
            row |= validate(average.model, store, val_rows, source, tasks, modalities, d["batch_eval"])
            history.append(row)
            sums, norms = {}, []
            log("  ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
            if t["select"] == "best" and row["score"] > best:
                best, best_state = row["score"], copy.deepcopy(average.model.state_dict())
    if best_state is not None:
        average.model.load_state_dict(best_state)
    learned = fit_reliability(cfg, store, average.model, source, objective) if reliability_share(cfg) else None
    info = {
        "history": history, "reliability": learned, "seconds": time.time() - started,
        "support": {task: model.support.mask[i].tolist() for i, task in enumerate(tasks)},
        "gradient_conflict_rate": balancer.conflicts / balancer.steps if balancer.steps else None,
        "training_rows": {s.name: len(s.rows) for s in streams},
        "training_patients": {s.name: len(np.unique(store.patient[s.rows])) for s in streams},
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
    }
    return average.model, info


def can_record(cfg: dict, source) -> bool:
    """Is every training step made of the same GPU operations, so that they can be launched together?"""
    return cfg["train"]["record"] and source.recordable and source.device.type == "cuda"


def next_batch(draws: list, store: RetinaStore, source, rng: np.random.Generator, progress: float) -> dict:
    parts = [store.batch(next(rows), source, rng, modalities=s.modalities, weight=s.weight) for rows, s in draws]
    return concat_batches(parts) | {"progress": torch.full((), progress, device=source.device)}


def fit_reliability(cfg: dict, store: RetinaStore, model: nn.Module, source, objective: Objective) -> dict:
    """Teach the reliability on patients whose labels the finished network has never seen.

    The network is almost always right about the eyes that it was trained on, so a reliability that
    learned from them would trust every image. The label losses stay as they were, but only the small
    reliability heads can lower them, as in stacked generalisation (Wolpert, 1992).
    """
    t, seed, device = cfg["train"], cfg["seed"], source.device
    streams = make_streams(cfg, store, source, seed, reliability=True)
    model.fusion.discount = True
    heads = model.fusion.reliability_heads().requires_grad_(True)
    optimizer = torch.optim.AdamW(parameter_groups(heads, 0.0, t["lr_head"], t["weight_decay"]), fused=device.type == "cuda")
    draws, rng, steps, losses = [(iter(s.sampler), s) for s in streams], np.random.default_rng([seed, 2]), t["reliability_steps"], []
    model.eval()

    def forward_backward(batch: dict) -> dict:
        with autocast(device, source.half_precision):
            out = model(batch)
        loss = sum(objective.label_losses(out, batch, batch["progress"]).values())
        loss.backward()
        return {"loss": loss.detach()}

    launch = RecordedStep(forward_backward, list(heads.parameters())) if can_record(cfg, source) else forward_backward
    backlog = Backlog(device)
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = t["lr_head"] * cosine_schedule(step, steps, steps // 20)
        losses.append(launch(next_batch(draws, store, source, rng, 1.0))["loss"].clone())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        backlog.wait()
    heads.requires_grad_(False)
    window = max(1, steps // 10)
    if not torch.stack(losses).isfinite().all():
        raise FloatingPointError("the loss was not finite while the reliability was learned")
    return {
        "first_loss": float(torch.stack(losses[:window]).mean()), "last_loss": float(torch.stack(losses[-window:]).mean()),
        "rows": {s.name: len(s.rows) for s in streams}, "patients": {s.name: len(np.unique(store.patient[s.rows])) for s in streams},
    }


def train_step(model, objective: Objective, balancer: TaskBalancer, batch: dict, progress: float | torch.Tensor, source) -> dict:
    """Forward and backward pass; gradients are left in .grad."""
    with autocast(source.device, source.half_precision):
        out = model(batch)
    task_losses, other, logs = objective(out, batch, progress)
    if balancer.separates_tasks:
        balancer.backward(task_losses, other, [p for p in model.parameters() if p.requires_grad])
    else:
        (balancer.total(task_losses) + other).backward()
    return logs


@torch.no_grad()
def predict(
    model: nn.Module, store: RetinaStore, rows: np.ndarray, source, condition: Condition = COMPLETE,
    modalities: tuple[str, ...] = MODALITIES, batch_size: int = 64,
) -> dict[str, np.ndarray]:
    """Per-record probabilities, evidence and fusion diagnostics."""
    model.eval()
    collected: dict[str, list[np.ndarray]] = {}

    def keep(key: str, value: torch.Tensor) -> None:
        collected.setdefault(key, []).append(value.float().cpu().numpy())

    for chunk in np.array_split(rows, max(1, math.ceil(len(rows) / batch_size))):
        batch = store.batch(chunk, source, None, condition, modalities)
        with autocast(source.device, source.half_precision):
            out = model(batch)
        for name, fused in out.tasks.items():
            keep(f"{name}_prob", fused.full.prob)
            keep(f"{name}_uncertainty", fused.full.uncertainty)
            keep(f"{name}_conflict", fused.conflict)
            keep(f"{name}_reliability", fused.reliability)
            keep(f"{name}_contributions", fused.contributions)
            if hasattr(fused.full, "alpha"):
                keep(f"{name}_alpha", fused.full.alpha)
        if out.quality is not None:
            keep("quality", out.quality)
    result = {k: np.concatenate(v) for k, v in collected.items()}
    result["rows"] = np.asarray(rows)
    return result


def primary_metric(task: str, prob: np.ndarray, y: np.ndarray) -> tuple[str, float]:
    """Quadratic weighted kappa for ordered tasks, AUROC otherwise."""
    if SPACES[task].ordinal:
        return "qwk", quadratic_kappa(prob.argmax(1), y, prob.shape[1])
    return "auroc", auroc(prob, y)


def validate(model, store, rows, source, tasks, modalities, batch_size) -> dict[str, float]:
    """Primary endpoint per task on the paired validation eyes and their mean ("score")."""
    pred = predict(model, store, rows, source, modalities=modalities, batch_size=batch_size)
    out, scores = {}, []
    for task, partition in (("dr", VIEWS["dr_three"]), ("dme", VIEWS["dme_binary"])):
        if task not in tasks:
            continue
        y = store.view(task, partition)[rows]
        known = y >= 0
        name, value = primary_metric(task, aggregate(pred[f"{task}_prob"], partition)[known], y[known])
        out[f"val_{task}_{name}"] = value
        scores.append(0.0 if math.isnan(value) else value)
    out["score"] = float(np.mean(scores))
    return out
