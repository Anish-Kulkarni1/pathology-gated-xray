"""Study-level bootstrap (percentile 95% CIs) and paired bootstrap differences.

Resampling weights W (B, N) ~ Multinomial(N, 1/N). Because every metric is a function of per-study
column sums, a replicate's sums are simply W @ stats. Paired comparisons reuse the same W for both
conditions (the same test studies are used in every condition).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import metrics_from_sums


def bootstrap_weights(n: int, reps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=reps).astype(np.float64)


def _sums(stats: pd.DataFrame, W: np.ndarray | None) -> dict[str, np.ndarray]:
    arr = stats.to_numpy(dtype=np.float64)
    tot = arr.sum(0) if W is None else W @ arr
    return {c: tot[..., k] for k, c in enumerate(stats.columns)}


def point_metrics(stats: pd.DataFrame) -> dict[str, float]:
    return {k: float(v) for k, v in metrics_from_sums(_sums(stats, None)).items()}


def _ci(samples: np.ndarray, level: float) -> tuple[float, float]:
    s = samples[~np.isnan(samples)]
    if len(s) == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(s, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def bootstrap_metrics(stats: pd.DataFrame, W: np.ndarray, level: float = 0.95) -> dict[str, dict[str, Any]]:
    point = point_metrics(stats)
    reps = metrics_from_sums(_sums(stats, W))
    return {k: {"value": point[k], "ci_low": _ci(np.asarray(reps[k], dtype=float), level)[0], "ci_high": _ci(np.asarray(reps[k], dtype=float), level)[1]} for k in point}


def paired_difference(stats_a: pd.DataFrame, stats_b: pd.DataFrame, W: np.ndarray, keys: list[str], level: float = 0.95) -> dict[str, dict[str, float]]:
    """Point estimate and CI of metric(a) - metric(b) using identical resamples."""
    if len(stats_a) != len(stats_b):
        raise ValueError("paired bootstrap requires the same studies in both conditions")
    pa, pb = point_metrics(stats_a), point_metrics(stats_b)
    ra, rb = metrics_from_sums(_sums(stats_a, W)), metrics_from_sums(_sums(stats_b, W))
    out = {}
    for k in keys:
        d = np.asarray(ra[k], dtype=float) - np.asarray(rb[k], dtype=float)
        lo, hi = _ci(d, level)
        out[k] = {"diff": pa[k] - pb[k], "ci_low": lo, "ci_high": hi}
    return out
