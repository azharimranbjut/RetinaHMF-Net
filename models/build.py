"""Model factory driven by the configuration."""
from __future__ import annotations

from torch import nn

from utils.config import resolve

from .backbone import DualEncoder
from .baselines import BaselineModel, EarlyFusionEncoder
from .encoders import ImageEncoder, PrecomputedTokens
from .published import MODELS as PUBLISHED_MODELS
from .retinahmf import RetinaHMF


def build_encoder(cfg: dict, modality: str, pretrained: bool) -> ImageEncoder:
    m = cfg["model"]
    return ImageEncoder(
        m[f"{modality}_backbone"], cfg["data"][f"{modality}_size"], pretrained=pretrained,
        drop_path=m["drop_path"], grad_checkpointing=m["grad_checkpointing"],
    )


def stage1_encoder(cfg: dict, modality: str) -> ImageEncoder:
    """The encoder with the weights of stage 1 (unpaired data only), ``model.stage1`` names another stage-1 training."""
    encoder = build_encoder(cfg, modality, pretrained=False)
    encoder.load_backbone(resolve(cfg["paths"]["checkpoints"]) / f"pretrain_{modality}{cfg['model'].get('stage1', '')}.pt")
    return encoder


def build_model(cfg: dict, token_dims: dict[str, int] | None = None) -> nn.Module:
    """``token_dims`` switches to cached tokens of the frozen encoders."""
    m = cfg["model"]
    tasks = tuple(m["tasks"])
    if m["fusion"] == "early":
        if token_dims is not None:
            raise ValueError("early fusion mixes pixels and cannot use cached tokens; set train.encoder=finetune")
        encoder = EarlyFusionEncoder(
            m["fundus_backbone"], cfg["data"]["fundus_size"], m["dim"], m["pretrained"], m["drop_path"], m["grad_checkpointing"]
        )
        return BaselineModel(encoder, tasks, m)

    if token_dims is not None:
        parts = [PrecomputedTokens(token_dims[k]) for k in ("fundus", "oct")]
    elif m["init"] == "unimodal":
        parts = [stage1_encoder(cfg, k) for k in ("fundus", "oct")]
    elif m["init"] == "imagenet":
        parts = [build_encoder(cfg, k, m["pretrained"]) for k in ("fundus", "oct")]
    else:
        raise ValueError(f"unknown model.init: {m['init']}")
    encoder = DualEncoder(*parts, m["dim"])
    if m["fusion"].startswith("eyemost") and cfg["train"]["partitions"] != "decision":
        raise ValueError("EyeMoSt+ knows only the reported classes, so it needs train.partitions: decision")
    if m["fusion"] in PUBLISHED_MODELS:
        return PUBLISHED_MODELS[m["fusion"]](encoder, tasks, m)
    return RetinaHMF(encoder, tasks, m) if m["fusion"] == "evidence" else BaselineModel(encoder, tasks, m)


def count_parameters(model: nn.Module) -> dict[str, float]:
    encoder = sum(p.numel() for n, p in model.named_parameters() if "encoder.backbone" in n)
    total = sum(p.numel() for p in model.parameters())
    return {"total_m": total / 1e6, "encoders_m": encoder / 1e6, "fusion_m": (total - encoder) / 1e6}
