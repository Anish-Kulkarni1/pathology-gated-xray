"""Uniform entry point for the selection strategies C1 / C2 / A / B over top-K candidate arrays."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.retrieval.gating import Selection, contradiction_score, contradiction_select, hard_gate, naive_top1, rerank_select

STRATEGIES = ("C1", "C2", "A", "B")


def select(
    strategy: str, params: dict[str, Any], cand_states: np.ndarray, cand_sims: np.ndarray,
    probs: np.ndarray, active: np.ndarray, weights: np.ndarray, unc_weight: float, normal_weight: float, eps: float = 1e-8,
) -> Selection:
    """Run one strategy. ``params`` holds k (and tau_pos/tau_abn, theta or alpha as appropriate)."""
    k = int(params.get("k", cand_sims.shape[1]))
    st, si = cand_states[:, :k], cand_sims[:, :k]
    if strategy == "C1":
        return naive_top1(si)
    if strategy == "C2":
        return hard_gate(st, probs, active, float(params["tau_pos"]), float(params["tau_abn"]))
    scores = contradiction_score(st, probs, active, weights, unc_weight, normal_weight)
    if strategy == "A":
        theta = params.get("theta")
        return contradiction_select(scores, None if theta is None else float(theta))
    if strategy == "B":
        return rerank_select(si, scores, float(params["alpha"]), eps)
    raise ValueError(f"unknown strategy {strategy}")
