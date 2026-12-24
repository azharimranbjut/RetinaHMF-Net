"""Stage 3: train the fusion model on one fold, calibrate it and run the locked test.

    python -I run.py training.train_multimodal --name retinahmf --set data.fold=0 seed=0
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import yaml

from evaluation.evaluate import evaluate_run, headline
from models.build import build_model, count_parameters
from training.anchor import anchored
from training.engine import fit
from training.retina_dataset import PixelSource, RetinaStore, TokenSource
from utils.common import get_device, seed_everything, write_json
from utils.config import config_from_args, resolve


def run_folder(cfg: dict, name: str) -> Path:
    return resolve(cfg["paths"]["results"]) / name / f"seed{cfg['seed']}" / f"fold{cfg['data']['fold']}"


def run(cfg: dict, name: str, store: RetinaStore | None = None, tokens: TokenSource | None = None, log=print) -> dict:
    """Train one configuration on one fold and evaluate it; returns the metrics dictionary."""
    folder = run_folder(cfg, name)
    seed_everything(cfg["seed"])
    device = get_device()
    store = store or RetinaStore(cfg)
    store.use_fold(cfg["data"]["fold"], cfg["data"]["folds"])
    store.use_photographs(cfg["data"]["wide_field"])
    anchor_info = None
    if cfg["train"]["encoder"] == "frozen":
        source = tokens or TokenSource(cfg, device)
        if cfg["model"]["fusion"] == "focus":
            source, anchor, anchor_info = anchored(cfg, store, source, log)
            seed_everything(cfg["seed"])  # the network starts as if the anchor had not been trained before it
        model, new_source = build_model(cfg, source.dims), lambda: source
        if cfg["model"]["fusion"] == "focus":
            model.anchor.load(anchor)
    elif cfg["train"]["encoder"] == "finetune":
        source = PixelSource(cfg, device, cfg["seed"])
        model, new_source = build_model(cfg), lambda: PixelSource(cfg, device, cfg["evaluation"]["corruption_seed"])
    else:
        raise ValueError(f"unknown train.encoder: {cfg['train']['encoder']}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model, info = fit(cfg, store, model, source, log)
    started = time.time()
    results = evaluate_run(cfg, store, model, new_source, folder)
    info |= {"evaluation_seconds": time.time() - started, "parameters": count_parameters(model)}
    if anchor_info is not None:
        info["anchor"] = anchor_info
    (folder / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if cfg["train"]["save_checkpoint"]:
        torch.save({"model": model.state_dict(), "operating_point": results["operating_point"], "config": cfg}, folder / "model.pt")
    write_json(folder / "training.json", info)  # written last: its presence marks a finished run
    log(f"[{name} seed {cfg['seed']} fold {cfg['data']['fold']}] {headline(results)}  ({info['seconds']:.0f}s)")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="retinahmf")
    arguments, config = config_from_args(parser)
    run(config, arguments.name)
