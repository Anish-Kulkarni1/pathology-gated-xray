"""Pathology gating over retrieved top-K candidates (vectorised over studies).

Inputs shared by all strategies:
  cand_states : (n, K, L) label-state codes of each candidate report (labeler output)
  cand_sims   : (n, K)    retrieval scores, sorted decreasing along K
  probs       : (n, L)    predicted image probabilities p_c (NaN where no classifier)
  active      : (L,)      bool, labels the gate may use (validated classifiers; never No Finding)

Every strategy returns ``Selection``: ``choice`` (n,) = index into K, or -1 for abstention.
An abstention returns no report; a rejected candidate is never returned.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.data.schema import FINDING_MASK, NO_FINDING, PATHOLOGY_MASK, POS, UNC

ABSTAIN = -1


@dataclass
class Selection:
    choice: np.ndarray                 # (n,) int, -1 = abstain
    reason: np.ndarray                 # (n,) str
    extra: dict = field(default_factory=dict)

    @property
    def answered(self) -> np.ndarray:
        return self.choice != ABSTAIN

    @property
    def coverage(self) -> float:
        return float(self.answered.mean()) if len(self.choice) else float("nan")


def _is(states: np.ndarray, code: float) -> np.ndarray:
    return np.nan_to_num(states, nan=-9.0) == code


def _max_active_pathology_prob(probs: np.ndarray, active: np.ndarray) -> np.ndarray:
    """max_c p_c over active pathology labels (Support Devices / No Finding excluded); 0 if none."""
    mask = active & PATHOLOGY_MASK
    if not mask.any():
        return np.zeros(len(probs))
    return np.nan_to_num(probs[:, mask], nan=0.0).max(axis=1)


# --- C1: naive -----------------------------------------------------------------------------------
def naive_top1(cand_sims: np.ndarray) -> Selection:
    n = cand_sims.shape[0]
    return Selection(np.zeros(n, dtype=int), np.full(n, "top1", dtype=object))


# --- C2: hard gate -------------------------------------------------------------------------------
def hard_gate_reject(cand_states: np.ndarray, probs: np.ndarray, active: np.ndarray, tau_pos: float, tau_abn: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (rule1, rule2) boolean rejection masks, each (n, K).

    Rule 1: candidate has a definite POS on an active finding label c with p_c < tau_pos.
    Rule 2: candidate is normal (No Finding POS) while some active pathology has p_c > tau_abn.
    UNC candidate claims are ignored by the hard gate (documented).
    """
    use = active & FINDING_MASK
    p = np.nan_to_num(probs, nan=1.0)  # never reject on a label without a probability
    low = (p < tau_pos) & use          # (n, L)
    rule1 = np.any(_is(cand_states, POS) & low[:, None, :], axis=2)
    confident_abnormal = _max_active_pathology_prob(probs, active) > tau_abn  # (n,)
    rule2 = _is(cand_states[:, :, NO_FINDING], POS) & confident_abnormal[:, None]
    return rule1, rule2


def hard_gate(cand_states: np.ndarray, probs: np.ndarray, active: np.ndarray, tau_pos: float, tau_abn: float, k: int | None = None) -> Selection:
    """Walk candidates in similarity order; return the first accepted one, else abstain."""
    states = cand_states[:, :k] if k else cand_states
    rule1, rule2 = hard_gate_reject(states, probs, active, tau_pos, tau_abn)
    reject = rule1 | rule2
    accepted = ~reject
    any_ok = accepted.any(axis=1)
    first = np.where(any_ok, accepted.argmax(axis=1), ABSTAIN)
    reason = np.where(any_ok, "accepted", "abstain_all_rejected").astype(object)
    return Selection(first.astype(int), reason, {"rule1_rejections": rule1, "rule2_rejections": rule2, "rejected": reject})


# --- A: weighted contradiction score -------------------------------------------------------------
def contradiction_score(
    cand_states: np.ndarray, probs: np.ndarray, active: np.ndarray, weights: np.ndarray,
    unc_weight: float = 0.5, normal_weight: float = 1.0,
) -> np.ndarray:
    """S(r) = sum_{c active} w_c [ 1{POS}(1-p_c) + unc_weight*1{UNC}(1-p_c) + 1{NEG} p_c ]
              + normal_weight * 1{r normal} * max_{c active pathology} p_c.

    UNM contributes 0. No Finding is never a scored label (it enters only via the normal term).
    """
    use = active & FINDING_MASK
    w = np.where(use, weights, 0.0)                    # (L,)
    p = np.nan_to_num(probs, nan=0.5)[:, None, :]      # (n, 1, L); NaN only where w == 0 anyway
    pos, unc = _is(cand_states, POS), _is(cand_states, UNC)
    neg = _is(cand_states, 0.0)
    per_label = pos * (1 - p) + unc_weight * unc * (1 - p) + neg * p
    s = (per_label * w[None, None, :]).sum(axis=2)
    normal = _is(cand_states[:, :, NO_FINDING], POS)
    s = s + normal_weight * normal * _max_active_pathology_prob(probs, active)[:, None]
    return s


def contradiction_select(scores: np.ndarray, theta: float | None) -> Selection:
    """argmin S over candidates (ties -> earlier rank = higher similarity); abstain if min S > theta."""
    best = scores.argmin(axis=1)
    best_s = scores[np.arange(len(scores)), best]
    abstain = (best_s > theta) if theta is not None else np.zeros(len(scores), bool)
    choice = np.where(abstain, ABSTAIN, best).astype(int)
    reason = np.where(abstain, "abstain_min_score_above_theta", "min_contradiction").astype(object)
    return Selection(choice, reason, {"min_score": best_s})


# --- B: similarity + pathology rerank ------------------------------------------------------------
def zscore(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise z-score over candidates; rows with std <= eps map to 0 (covers K=1 and ties)."""
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    safe = np.where(sd > eps, sd, 1.0)
    return np.where(sd > eps, (x - mu) / safe, 0.0)


def rerank_select(cand_sims: np.ndarray, scores: np.ndarray, alpha: float, eps: float = 1e-8) -> Selection:
    """score = alpha * z(sim) - (1 - alpha) * z(S); argmax with ties -> earlier rank. Never abstains."""
    combined = alpha * zscore(cand_sims, eps) - (1 - alpha) * zscore(scores, eps)
    # Stable tie-breaking: tiny rank penalty is avoided; argmax already returns the first maximum.
    choice = combined.argmax(axis=1).astype(int)
    return Selection(choice, np.full(len(choice), "rerank", dtype=object), {"combined": combined})


def choose_states(cand_states: np.ndarray, selection: Selection) -> np.ndarray:
    """(n, L) states of the chosen report; all-NaN rows for abstentions."""
    n, _, L = cand_states.shape
    out = np.full((n, L), np.nan)
    ok = selection.answered
    out[ok] = cand_states[np.arange(n)[ok], selection.choice[ok]]
    return out
