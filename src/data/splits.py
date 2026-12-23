"""Seeded random grouped split by study uid.

Deliberately takes **no label input**: the split is constructed before any labeling so that no label
information (labeler, MeSH or Problems) can influence it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

SPLITS = ("train", "val", "test")


def make_splits(uids: Sequence[str], ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    """Sort uids, permute with ``default_rng(seed)`` and cut into train/val/test.

    Every view of a study shares its uid, so views can never be separated across splits.
    """
    if abs(sum(ratios[s] for s in SPLITS) - 1.0) > 1e-6:
        raise ValueError(f"split ratios must sum to 1, got {ratios}")
    unique = sorted(set(map(str, uids)))
    if len(unique) != len(uids):
        raise ValueError("make_splits expects one entry per study uid (duplicates found)")
    n = len(unique)
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(round(ratios["train"] * n))
    n_val = int(round(ratios["val"] * n))
    shuffled = [unique[i] for i in order]
    out = {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train:n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val:]),
    }
    return out
