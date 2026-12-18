"""C3: controlled mismatch injection (evaluation-only stress test).

Procedure (fully deterministic given ``seed``):
1. Sort the query uids; draw one permutation with ``rng_for(seed, "inject_perm")``. For rate rho, the
   first ceil(rho * N) uids of that permutation are corrupted. Hence the 25% set is a subset of the
   50% set, and every condition sees the same corrupted studies.
2. For each corrupted study, the mismatched report is drawn uniformly (``rng_for(seed, "inject", uid)``)
   from TRAIN library reports whose definite-POS set (14 labels, incl. No Finding) is non-empty and
   disjoint from the reference POS set. This includes normal reports for abnormal studies and
   abnormal reports for normal studies.
3. The mismatched report is inserted at rank 1 with similarity equal to the original top-1 score; the
   remaining candidates shift down one rank and the list is truncated back to K.

Reference labels are used only to construct this stress test. Injection is never used to fit the
classifier or to tune any threshold.
"""

from __future__ import annotations

import math

import numpy as np

from src.data.schema import positives
from src.utils.seed import rng_for


def corrupted_mask(uids: list[str], rate: float, seed: int) -> np.ndarray:
    order = np.argsort(np.asarray(uids, dtype=str), kind="stable")
    perm = rng_for(seed, "inject_perm").permutation(len(uids))
    m = math.ceil(rate * len(uids))
    chosen = order[perm[:m]]
    mask = np.zeros(len(uids), dtype=bool)
    mask[chosen] = True
    return mask


def mismatched_report(uid: str, ref_states_row: np.ndarray, lib_pos: np.ndarray, seed: int) -> int:
    ref_pos = positives(ref_states_row)
    eligible = np.where(lib_pos.any(axis=1) & ~(lib_pos & ref_pos[None, :]).any(axis=1))[0]
    if len(eligible) == 0:
        raise ValueError(f"no mismatched library report available for study {uid}")
    return int(eligible[rng_for(seed, "inject", uid).integers(len(eligible))])


def inject(
    cand_idx: np.ndarray, cand_sims: np.ndarray, uids: list[str], ref_states: np.ndarray,
    lib_states: np.ndarray, rate: float, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (new_idx, new_sims, corrupted mask (n,), injected library index (n,), -1 if none)."""
    mask = corrupted_mask(uids, rate, seed)
    new_idx, new_sims = cand_idx.copy(), cand_sims.copy()
    injected = np.full(len(uids), -1, dtype=int)
    lib_pos = positives(lib_states)
    for i in np.where(mask)[0]:
        j = mismatched_report(uids[i], ref_states[i], lib_pos, seed)
        injected[i] = j
        new_idx[i] = np.concatenate([[j], cand_idx[i, :-1]])
        new_sims[i] = np.concatenate([[cand_sims[i, 0]], cand_sims[i, :-1]])
    return new_idx, new_sims, mask, injected
