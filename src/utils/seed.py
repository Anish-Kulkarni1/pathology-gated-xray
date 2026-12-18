"""Global seeding for reproducibility."""

from __future__ import annotations

import os
import random
import sys

import numpy as np


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (only if torch is already imported).

    torch is not imported here on purpose: on macOS, loading torch and faiss into one process can abort
    with duplicate OpenMP runtimes. Stages that use torch (BiomedCLIP) call ``seed_torch`` themselves.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if "torch" in sys.modules:
        seed_torch(seed)


def seed_torch(seed: int) -> None:
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def rng_for(seed: int, *keys: object) -> np.random.Generator:
    """Derive an independent, reproducible generator from a base seed and arbitrary keys.

    Used so that e.g. the injected report for study ``uid`` is identical across conditions.
    """
    import hashlib

    digest = hashlib.sha256(("|".join([str(seed), *map(str, keys)])).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))
