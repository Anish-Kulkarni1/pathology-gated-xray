"""Shared CLI plumbing for experiment stages (adds the repo root to sys.path)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import Config, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402


def parse_args(description: str, extra: Callable[[argparse.ArgumentParser], None] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default="configs/default.yaml", help="YAML config (default: configs/default.yaml)")
    if extra:
        extra(parser)
    return parser.parse_args()


def setup(args: argparse.Namespace) -> Config:
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    return cfg
