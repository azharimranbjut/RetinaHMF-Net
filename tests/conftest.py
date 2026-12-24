"""Synthetic images and trained stages shared by the pipeline tests."""
import pytest
import torch

from preprocessing.build_cache import build
from preprocessing.make_synthetic import make
from training.extract_tokens import extract
from training.pretrain import pretrain
from training.retina_dataset import RetinaStore, TokenSource
from utils.config import load_config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("toy")
    make(root / "raw").to_csv(root / "raw_manifest.csv", index=False)
    build(root / "raw_manifest.csv", root / "manifest.csv", root / "cache", root / "raw", workers=4)
    views = {"dr": "dr_three", "dme": "dme_binary"}
    return load_config(
        overrides={
            "paths.manifest": str(root / "manifest.csv"), "paths.cache": str(root / "cache"),
            "paths.checkpoints": str(root / "ckpt"), "paths.results": str(root / "results" / "runs"),
            "data.fundus_size": 96, "data.oct_size": 96,
            "model.fundus_backbone": "resnet18", "model.oct_backbone": "resnet18", "model.pretrained": False,
            "model.drop_path": 0.0, "model.dim": 64, "model.dropout": 0.0,
            "pretrain.fundus": {"steps": 240, "batch": 32, "lr": 1e-3, "ema": 0.95, "validate_every": 120},
            "pretrain.oct": {"steps": 200, "batch": 32, "lr": 1e-3, "ema": 0.95, "validate_every": 100},
            "tokens.views_paired": 4, "tokens.views_unpaired": 4, "train.steps": 150, "train.reliability_steps": 60, "train.lr_head": 1e-3, "train.ema": 0.9, "train.validate_every": 75,
            "evaluation.sets": [
                {"name": "paired", "role": "paired", "split": "test", "views": views, "robustness": True},
                {"name": "external", "role": "paired", "split": "external", "views": views},
                {"name": "fundus_only", "role": "fundus", "split": "test", "views": {"dr": "dr_five"}},
            ],
        }
    )


@pytest.fixture(scope="module")
def store(cfg):
    data = RetinaStore(cfg)
    data.use_fold(0, 5)
    return data


@pytest.fixture(scope="module")
def stage_one(cfg, store):
    return {kind: pretrain(cfg, kind, store) for kind in ("fundus", "oct")}


@pytest.fixture(scope="module")
def tokens(cfg, store, stage_one):
    for kind in ("fundus", "oct"):
        extract(cfg, kind, store)
    return TokenSource(cfg, DEVICE)
