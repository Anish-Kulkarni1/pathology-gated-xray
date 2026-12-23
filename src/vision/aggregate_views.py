"""Study-level image representation from per-view embeddings.

Aggregation (one study = one ``uid``):

1. L2-normalise every view embedding.
2. Within each projection (frontal, lateral), average that projection's views.
3. L2-normalise each projection representation.
4. Average the available projection representations (one or two).
5. L2-normalise the result.

A study with two frontal views and one lateral view therefore gives the frontal and lateral
*projections* equal weight, rather than counting the frontal side twice. A study with only one
projection (e.g. lateral-only) is that projection's normalised mean. Views of a study are never
treated as separate studies.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from src.utils.compat import zip_strict

PROJECTIONS = ("frontal", "lateral")


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


def canonical_projection(value: str) -> str:
    """Map a projections-CSV value to ``frontal`` or ``lateral``; anything else is an error."""
    v = str(value).strip().lower()
    for p in PROJECTIONS:
        if v.startswith(p):
            return p
    raise ValueError(f"unknown projection value {value!r}; expected Frontal or Lateral")


def aggregate_study_embeddings(
    view_emb: np.ndarray, view_uids: Sequence[str], study_uids: Sequence[str],
    view_projections: Sequence[str], frontal_only: bool = False, degenerate_tol: float = 1e-6,
) -> np.ndarray:
    """Return (n_studies, d) unit-norm study embeddings in ``study_uids`` order.

    ``frontal_only`` (val ablation) uses only the frontal representation when a study has one.
    Raises if a study has no views, a projection value is unknown, or the projection average is
    numerically degenerate (frontal and lateral representations cancelling out).
    """
    view_emb = l2_normalize(view_emb)
    if not (len(view_emb) == len(view_uids) == len(view_projections)):
        raise ValueError("view_emb, view_uids and view_projections must have the same length")
    proj = [canonical_projection(p) for p in view_projections]
    groups: dict[str, dict[str, list[int]]] = {}
    for i, (u, p) in enumerate(zip_strict(map(str, view_uids), proj)):
        groups.setdefault(u, {}).setdefault(p, []).append(i)

    out = np.zeros((len(study_uids), view_emb.shape[1]), dtype=np.float32)
    for k, uid in enumerate(map(str, study_uids)):
        by_proj = groups.get(uid)
        if not by_proj:
            raise KeyError(f"study {uid} has no view embeddings")
        if frontal_only and "frontal" in by_proj:
            by_proj = {"frontal": by_proj["frontal"]}
        reps = [l2_normalize(view_emb[idx].mean(axis=0)) for p, idx in sorted(by_proj.items())]
        mean = np.mean(reps, axis=0)
        if np.linalg.norm(mean) < degenerate_tol:
            raise ValueError(f"study {uid}: projection representations cancel out (degenerate average)")
        out[k] = mean
    return l2_normalize(out)
