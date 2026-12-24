"""Parameters, multiply-accumulate operations and GPU latency for one eye.

    python -I run.py experiments.measure_complexity

One eye is a fundus photograph and one B-scan, and in a second setting a volume of 16 B-scans.
All fusion rows are the cost of one fused answer. FOCUS also needs the two encoders of its anchor.
The parameters are all that a method trains, for IMDR also those of the student and of the estimators
of the mutual information, which a fused answer does not use. Run it while nothing else uses the GPU. The clock
of a laptop GPU changes with its load and temperature, so that every part is measured in several
rounds. Writes results/analysis/complexity.csv.
"""
from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from experiments.run_experiments import GROUPS
from models.build import build_encoder, build_model
from models.published import Edrl, Focus, Imdr
from training.anchor import ANCHOR
from training.engine import autocast
from utils.common import get_device
from utils.config import apply_overrides, config_from_args, resolve

FUSIONS = {
    "RetinaHMF-Net fusion": {}, "Concatenation": {"model.fusion": "concat", "model.evidential": False, "model.split": False},
    "Multimodal transformer": {"model.fusion": "transformer", "model.evidential": False, "model.split": False},
    "EyeMoSt+": GROUPS["published"]["published_eyemost"], "IMDR": GROUPS["published"]["published_imdr"],
    "EDRL": GROUPS["published"]["published_edrl"], "FOCUS": GROUPS["focus"]["published_focus"],
}


def count(run: Callable[[], object]) -> float:
    """Operations of one call. PyTorch does not count its fused attention kernel, so that is switched off here."""
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with FlopCounterMode(display=False) as counter:
            run()
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return counter.get_total_flops()


def latency(run: Callable[[], object], device: torch.device, repeats: int, warm_up: float = 3.0) -> float:
    """Median time in milliseconds until the result of one call is ready."""
    wait = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    begin, times = time.perf_counter(), []
    while len(times) < repeats:
        wait()
        start = time.perf_counter()
        run()
        wait()
        if start - begin > warm_up:  # until then a GPU at rest raises its clock, and memory is allocated
            times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def fused_answer(model: torch.nn.Module, batch: dict) -> object:
    """Only the answer from both images. A call of IMDR, EDRL or FOCUS would also answer from each image alone."""
    if not isinstance(model, (Imdr, Edrl, Focus)):
        return model(batch)
    if isinstance(model, Focus):  # the last token of every image is the vector of the anchor
        tokens, d = model.encode(batch), model.encoder.dim
        pooled = [tokens.pooled(tokens.fundus, 0), tokens.pooled(tokens.oct, 1)]
        return model._answer(pooled, tokens.available.float(), (batch["fundus"][:, -1, :d], batch["oct"][:, :, -1, :d]), batch["slice_mask"])
    tokens = model.encode(batch)
    if isinstance(model, Imdr):
        return [teacher(tokens, (True, True)) for teacher in model.teacher.values()]
    return [network("both", tokens, (True, True)) for network in model.network.values()]


def fake_tokens(grids: dict[str, torch.Tensor], scans: int, device: torch.device) -> dict:
    return {
        "fundus": grids["fundus"], "oct": grids["oct"][:, None].expand(-1, scans, -1, -1).contiguous(),
        "available": torch.ones(1, 2, device=device), "slice_mask": torch.ones(1, scans, dtype=torch.bool, device=device),
    }


@torch.no_grad()
def main(cfg: dict, repeats: int, rounds: int) -> pd.DataFrame:
    device, parts = get_device(), []

    def encode(encoder: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        with autocast(device):
            return encoder(x)

    def add_encoders(name: str, c: dict) -> dict[str, torch.Tensor]:
        """Rows for both encoders of a configuration; returns the tokens of one image of each kind."""
        out = {}
        for kind in ("fundus", "oct"):
            encoder = build_encoder(c, kind, pretrained=False).to(device, memory_format=torch.channels_last).eval()
            size = c["data"][f"{kind}_size"]
            for images in (1,) if kind == "fundus" else (1, 16):
                x = torch.randn(images, 3, size, size, device=device)
                out[kind] = encode(encoder, x)[:1].float()
                parts.append((f"{name}{kind} encoder", images, encoder, partial(encode, encoder, x)))
        return out

    grids = add_encoders("", cfg)
    dims = {k: g.shape[-1] for k, g in grids.items()}
    for name, overrides in FUSIONS.items():
        model = build_model(apply_overrides(cfg, overrides), dims).to(device).eval()
        model.single_answers = False
        seen = {k: torch.cat([g, g[:, :1]], 1) for k, g in grids.items()} if isinstance(model, Focus) else grids
        parts += [(name, 1 + scans, model, partial(fused_answer, model, fake_tokens(seen, scans, device))) for scans in (1, 16)]
    add_encoders("anchor of FOCUS, ", apply_overrides(cfg, ANCHOR))
    times = np.array([[latency(run, device, repeats) for *_, run in parts] for _ in range(rounds)])
    table = pd.DataFrame([{
        "component": name, "images": images, "parameters_m": sum(p.numel() for p in network.parameters()) / 1e6,
        "gmacs": count(run) / 2e9,  # PyTorch counts a multiplication and an addition as two operations
        "median_ms": np.median(t), "lowest_ms": t.min(), "highest_ms": t.max(),
    } for (name, images, network, run), t in zip(parts, times.T)])
    folder = resolve(cfg["paths"]["results"]).parent / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    table.to_csv(folder / "complexity.csv", index=False)
    print(table.round(3).to_string(index=False))
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=100, help="calls in one round")
    parser.add_argument("--rounds", type=int, default=5)
    arguments, config = config_from_args(parser)
    main(config, arguments.repeats, arguments.rounds)
