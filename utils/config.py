"""YAML configuration with dotted command-line overrides."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path = "configs/default.yaml", overrides: dict | None = None) -> dict:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    return apply_overrides(cfg, overrides or {})


def apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Set dotted keys; an unknown key is an error because it is almost always a typo."""
    cfg = copy.deepcopy(cfg)
    for dotted, value in overrides.items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"unknown configuration key: {dotted}")
        node[leaf] = value
    return cfg


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, _, value = pair.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def config_from_args(parser: argparse.ArgumentParser) -> tuple[argparse.Namespace, dict]:
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override, e.g. train.steps=400")
    args = parser.parse_args()
    return args, load_config(args.config, parse_overrides(args.set))


def resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path
