"""Baselines B1 (constant normal), B2 (random), B3 (oracle; test-only upper bound) and oracle@K.

B3 and oracle@K use the TEST REFERENCE LABELS to choose a report. They are upper bounds that no
deployable system can achieve and are reported only as such.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src.data.schema import NO_FINDING, positives
from src.data.text import normalised_for_dedup
from src.utils.seed import rng_for


def constant_normal_index(report_text: list[str], states: np.ndarray) -> int:
    """Library index of the most frequent normalised report text among No-Finding-POS train reports."""
    normal = np.where(positives(states[:, NO_FINDING]))[0]
    if len(normal) == 0:
        raise ValueError("no No-Finding-positive report in the library")
    norm_text = [normalised_for_dedup(report_text[i]) for i in normal]
    most_common, _ = Counter(norm_text).most_common(1)[0]
    return int(normal[norm_text.index(most_common)])


def random_indices(n_queries: int, library_size: int, seed: int, uids: list[str]) -> np.ndarray:
    """One uniformly random library report per query, seeded per query uid."""
    return np.array([int(rng_for(seed, "B2", u).integers(library_size)) for u in uids[:n_queries]])


def example_f1(ref_pos: np.ndarray, lib_pos: np.ndarray) -> np.ndarray:
    """Example-level F1 between each reference POS set (n, L) and each library POS set (m, L) -> (n, m).

    Defined as 1 when both sets are empty.
    """
    r = ref_pos.astype(np.float32)
    lib = lib_pos.astype(np.float32)
    tp = r @ lib.T
    denom = r.sum(1, keepdims=True) + lib.sum(1)[None, :]
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 1.0)


def oracle_indices(ref_states: np.ndarray, lib_states: np.ndarray, sims: np.ndarray) -> np.ndarray:
    """B3: library report maximising example F1 vs the reference labels; ties -> highest retrieval score."""
    f1 = example_f1(positives(ref_states), positives(lib_states))
    best = f1.max(axis=1, keepdims=True)
    masked = np.where(np.isclose(f1, best), sims, -np.inf)
    return masked.argmax(axis=1)


def oracle_at_k(ref_states: np.ndarray, cand_states: np.ndarray) -> np.ndarray:
    """Oracle@K: best of the retrieved K candidates by example F1; ties -> earlier rank. Returns index into K."""
    ref_pos = positives(ref_states).astype(np.float32)[:, None, :]       # (n,1,L)
    cand_pos = positives(cand_states).astype(np.float32)                  # (n,K,L)
    tp = (ref_pos * cand_pos).sum(2)
    denom = ref_pos.sum(2) + cand_pos.sum(2)
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 1.0)
    return f1.argmax(axis=1)
