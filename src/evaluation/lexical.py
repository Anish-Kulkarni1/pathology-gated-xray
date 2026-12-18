"""Lexical-overlap metrics: corpus BLEU-1..4 and ROUGE-L.

These measure word overlap with the reference report. They are NOT clinical correctness metrics.

Implemented from per-study sufficient statistics so that study-level bootstrap resampling is exact
and cheap. The formulas follow the ``pycocoevalcap`` implementations used by R2Gen (BLEU with the
same smoothing constants and brevity penalty; ROUGE-L F-measure with beta = 1.2, averaged over
studies). ``tests/test_metrics.py`` cross-checks against pycocoevalcap when it is installed.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

_NON_ALNUM = re.compile(r"[^a-z0-9. ]")
_TINY, _SMALL = 1e-15, 1e-9
ROUGE_BETA = 1.2


def lexical_tokens(text: str) -> list[str]:
    """R2Gen-style normalisation: lower-case, drop punctuation except sentence periods (kept as tokens)."""
    t = _NON_ALNUM.sub(" ", (text or "").lower())
    t = t.replace(".", " . ")
    toks = t.split()
    # collapse repeated periods
    out: list[str] = []
    for tok in toks:
        if tok == "." and (not out or out[-1] == "."):
            continue
        out.append(tok)
    return out


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_stats(hyp: list[str], ref: list[str], max_n: int = 4) -> np.ndarray:
    """[match_1..match_4, total_1..total_4, hyp_len, ref_len] for one study."""
    out = np.zeros(2 * max_n + 2)
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        out[n - 1] = sum(min(c, r[g]) for g, c in h.items())
        out[max_n + n - 1] = max(len(hyp) - n + 1, 0)
    out[2 * max_n] = len(hyp)
    out[2 * max_n + 1] = len(ref)
    return out


def bleu_from_stats(stats: np.ndarray, max_n: int = 4) -> np.ndarray:
    """Corpus BLEU-1..max_n from summed stats. ``stats`` shape (..., 2*max_n+2) -> (..., max_n)."""
    matches, totals = stats[..., :max_n], stats[..., max_n:2 * max_n]
    hyp_len, ref_len = stats[..., 2 * max_n], stats[..., 2 * max_n + 1]
    logp = np.log((matches + _TINY) / (totals + _SMALL))
    cum = np.cumsum(logp, axis=-1) / np.arange(1, max_n + 1)
    ratio = (hyp_len + _TINY) / (ref_len + _SMALL)
    bp = np.where(ratio < 1, np.exp(1 - 1 / np.maximum(ratio, 1e-300)), 1.0)
    return np.exp(cum) * bp[..., None]


def _lcs(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(hyp: list[str], ref: list[str], beta: float = ROUGE_BETA) -> float:
    lcs = _lcs(hyp, ref)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(hyp), lcs / len(ref)
    return ((1 + beta**2) * prec * rec) / (rec + beta**2 * prec)
