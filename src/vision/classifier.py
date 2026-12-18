"""Masked multi-label logistic regression over frozen study image embeddings.

One independent ``LogisticRegression`` per label. Primary target mode ``masked`` trains each label
only on studies whose label is a definite POS (1) or NEG (0); UNC and UNM are masked out.
Sensitivity mode ``unm_as_neg`` additionally treats UNM as NEG (UNC still masked).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.schema import LABELS, NEG, NUM_LABELS, POS


def make_targets(states: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (y in {0,1}, mask of usable entries) from label-state codes."""
    filled = np.nan_to_num(states, nan=-9.0)
    y = (filled == POS).astype(int)
    if mode == "masked":
        mask = (filled == POS) | (filled == NEG)
    elif mode == "unm_as_neg":
        mask = (filled == POS) | (filled == NEG) | np.isnan(states)
    else:
        raise ValueError(f"unknown target mode {mode}")
    return y, mask


@dataclass
class LabelModel:
    label: str
    model: Pipeline | None
    C: float | None
    status: str  # "trained" | reason the label has no classifier
    val_auroc: float = float("nan")
    val_ap: float = float("nan")
    stats: dict = field(default_factory=dict)


class MaskedMultiLabelLR:
    def __init__(self, C_grid: list[float], min_pos: int, min_neg: int, max_iter: int, mode: str, seed: int) -> None:
        self.C_grid, self.min_pos, self.min_neg = C_grid, min_pos, min_neg
        self.max_iter, self.mode, self.seed = max_iter, mode, seed
        self.models: list[LabelModel] = []

    def fit(self, X_tr: np.ndarray, S_tr: np.ndarray, X_va: np.ndarray, S_va: np.ndarray) -> MaskedMultiLabelLR:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return self._fit(X_tr, S_tr, X_va, S_va)

    def _fit(self, X_tr: np.ndarray, S_tr: np.ndarray, X_va: np.ndarray, S_va: np.ndarray) -> MaskedMultiLabelLR:
        y_tr, m_tr = make_targets(S_tr, self.mode)
        y_va, m_va = make_targets(S_va, self.mode)
        self.models = []
        for j, lab in enumerate(LABELS):
            stats = _support(S_tr[:, j], "train") | _support(S_va[:, j], "val")
            ytr, yva = y_tr[m_tr[:, j], j], y_va[m_va[:, j], j]
            npos, nneg = int(ytr.sum()), int(len(ytr) - ytr.sum())
            stats.update({"train_used_pos": npos, "train_used_neg": nneg, "val_used_pos": int(yva.sum()), "val_used_neg": int(len(yva) - yva.sum())})
            if npos < self.min_pos or nneg < self.min_neg:
                self.models.append(LabelModel(lab, None, None, f"insufficient train support (pos={npos}, neg={nneg})", stats=stats))
                continue
            val_ok = 0 < yva.sum() < len(yva)
            if not val_ok:
                # No val positives or negatives: cannot select C or validate; default C=1, gate-inactive.
                clf = self._new(1.0).fit(X_tr[m_tr[:, j]], ytr)
                self.models.append(LabelModel(lab, clf, 1.0, "trained (no val positives/negatives)", stats=stats))
                continue
            # C is selected by val LOG-LOSS (a proper scoring rule), not AUROC: the gate thresholds act on
            # probability values, and AUROC is blind to probabilities compressed towards 0.5.
            best: tuple[float, float, Pipeline] | None = None
            for C in self.C_grid:
                clf = self._new(C).fit(X_tr[m_tr[:, j]], ytr)
                loss = log_loss(yva, clf.predict_proba(X_va[m_va[:, j]])[:, 1], labels=[0, 1])
                if best is None or loss < best[0]:
                    best = (loss, C, clf)
            loss, C, clf = best
            pva = clf.predict_proba(X_va[m_va[:, j]])[:, 1]
            stats["val_log_loss"] = float(loss)
            self.models.append(LabelModel(lab, clf, C, "trained", float(roc_auc_score(yva, pva)), float(average_precision_score(yva, pva)), stats))
        return self

    def _new(self, C: float) -> Pipeline:
        """Standardise features (fit on train only) then balanced logistic regression."""
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=self.max_iter, solver="lbfgs", random_state=self.seed))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(n, NUM_LABELS) probabilities; NaN for labels without a classifier."""
        out = np.full((len(X), NUM_LABELS), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for j, lm in enumerate(self.models):
                if lm.model is not None:
                    out[:, j] = lm.model.predict_proba(X)[:, 1]
        return out

    def active_mask(self, min_auroc: float) -> np.ndarray:
        """Labels usable by the gate: trained, validated, val AUROC >= threshold, not No Finding."""
        return np.array([lm.label != "No Finding" and lm.model is not None and not np.isnan(lm.val_auroc) and lm.val_auroc >= min_auroc for lm in self.models])

    def reliability_weights(self) -> np.ndarray:
        """w_c = max(0, (AUROC_c - 0.5) / 0.5); 0 where no validated classifier."""
        return np.array([max(0.0, (lm.val_auroc - 0.5) / 0.5) if not np.isnan(lm.val_auroc) else 0.0 for lm in self.models])

    def summary(self, min_auroc: float) -> pd.DataFrame:
        active = self.active_mask(min_auroc)
        rows = []
        for j, lm in enumerate(self.models):
            rows.append({"label": lm.label, "status": lm.status, "C": lm.C, "val_auroc": lm.val_auroc, "val_ap": lm.val_ap,
                         "gate_active": bool(active[j]), **lm.stats})
        return pd.DataFrame(rows)


def _support(col: np.ndarray, prefix: str) -> dict:
    filled = np.nan_to_num(col, nan=-9.0)
    n = len(col)
    return {f"{prefix}_pos": int((filled == POS).sum()), f"{prefix}_neg": int((filled == NEG).sum()),
            f"{prefix}_unc": int((filled == -1).sum()), f"{prefix}_unm": int(np.isnan(col).sum()),
            f"{prefix}_prevalence_pos": float((filled == POS).mean()) if n else float("nan")}


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability-diagram bins (mean predicted vs observed frequency)."""
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            rows.append({"bin": b, "mean_pred": float(p[sel].mean()), "frac_pos": float(y[sel].mean()), "n": int(sel.sum())})
    return pd.DataFrame(rows)
