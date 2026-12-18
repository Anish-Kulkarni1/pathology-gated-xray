"""Per-study sufficient statistics and metric formulas (see reports/metrics_definitions.md).

A condition's output for N test studies is turned into a per-study statistics table. Every metric
is a function of column SUMS over studies, so the same code computes point estimates (weights = 1)
and study-level bootstrap replicates (multinomial weights).

Notation: A = answered (non-abstained) studies. P_out / P_ref = definite-POS label sets produced by
the labeler on output / reference.

Clinical (14 labels incl. No Finding; also 13-label variant):
  per label TP/FP/FN counted over A (answered mode) or over all N with abstention = empty report
  (all mode). micro-F1 = 2*sum TP / (2*sum TP + sum FP + sum FN); macro-F1 = mean per-label F1 over
  labels with reference support > 0.
Hallucination (13 finding labels, No Finding excluded), for c in P_out:
  X  explicit contradiction : ref(c) = NEG
  U  unsupported (primary)  : ref(c) in {NEG, UNM}
  Q  reference-uncertain    : ref(c) = UNC  (reported separately)
  strict                    : U union Q
  finding-level rate = sum |.| / sum |P_out|; study-level rate = #studies with |.|>=1 / |A| (or / N).
Copied subset: U intersect P_src. For verbatim retrieval P_out = P_src, so copied == U by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import FINDING_LABELS, FINDING_MASK, LABELS, NEG, POS, UNC
from src.evaluation.lexical import bleu_from_stats, bleu_stats, lexical_tokens, rouge_l


def _is(x: np.ndarray, code: float) -> np.ndarray:
    return np.nan_to_num(x, nan=-9.0) == code


def per_study_stats(
    out_states: np.ndarray, ref_states: np.ndarray, answered: np.ndarray,
    out_text: list[str | None], ref_text: list[str], src_states: np.ndarray | None = None,
    lexical: bool = True,
) -> pd.DataFrame:
    """Build the per-study statistics table for one condition.

    ``out_states`` rows for abstained studies are ignored (treated as an empty report).
    ``src_states`` = labels of the retrieved source report (defaults to ``out_states``: verbatim output).
    """
    n = len(ref_states)
    answered = answered.astype(bool)
    out = np.where(answered[:, None], out_states, np.nan)
    src = out if src_states is None else np.where(answered[:, None], src_states, np.nan)
    o_pos, r_pos = _is(out, POS), _is(ref_states, POS)
    cols: dict[str, np.ndarray] = {"answered": answered.astype(float), "one": np.ones(n)}

    # Clinical: answered mode (unanswered contribute nothing) and all mode (abstain = empty output).
    for j, lab in enumerate(LABELS):
        tp = (o_pos[:, j] & r_pos[:, j]).astype(float)
        fp = (o_pos[:, j] & ~r_pos[:, j]).astype(float)
        fn_all = (~o_pos[:, j] & r_pos[:, j]).astype(float)
        cols[f"tp|{lab}"] = tp
        cols[f"fp|{lab}"] = fp
        cols[f"fn_ans|{lab}"] = fn_all * answered
        cols[f"fn_all|{lab}"] = fn_all
        cols[f"sup_ans|{lab}"] = r_pos[:, j] * answered
        cols[f"sup_all|{lab}"] = r_pos[:, j].astype(float)

    # Hallucination over finding labels.
    fo = o_pos[:, FINDING_MASK]
    rf = ref_states[:, FINDING_MASK]
    x = fo & _is(rf, NEG)
    u = fo & (_is(rf, NEG) | np.isnan(rf))
    q = fo & _is(rf, UNC)
    strict = u | q
    s_pos = _is(src[:, FINDING_MASK], POS)
    cols["n_out_pos"] = fo.sum(1).astype(float)
    for name, m in (("X", x), ("U", u), ("Q", q), ("strict", strict)):
        cols[f"n_{name}"] = m.sum(1).astype(float)
        cols[f"has_{name}"] = (m.sum(1) > 0).astype(float)
    cols["n_copied_U"] = (u & s_pos).sum(1).astype(float)
    cols["n_copied_X"] = (x & s_pos).sum(1).astype(float)
    for k, lab in enumerate(FINDING_LABELS):
        cols[f"U|{lab}"] = u[:, k].astype(float)

    # Lexical (abstention -> empty hypothesis; answered-mode sums use answered-weighted columns).
    bstats = np.zeros((n, 10))
    rl = np.zeros(n)
    for i in range(n if lexical else 0):
        hyp = lexical_tokens(out_text[i]) if answered[i] and out_text[i] else []
        ref = lexical_tokens(ref_text[i])
        bstats[i] = bleu_stats(hyp, ref)
        rl[i] = rouge_l(hyp, ref) if hyp else 0.0
    for c in range(10):
        cols[f"bleu_all_{c}"] = bstats[:, c]
        cols[f"bleu_ans_{c}"] = bstats[:, c] * answered
    cols["rouge_all"] = rl
    cols["rouge_ans"] = rl * answered
    return pd.DataFrame(cols)


def _safe_div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)


def metrics_from_sums(s: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute all scalar metrics from column sums (each value scalar or (B,) array)."""
    m: dict[str, np.ndarray] = {}
    N, A = s["one"], s["answered"]
    m["coverage"] = _safe_div(A, N)
    m["abstention_rate"] = 1 - m["coverage"]
    for mode in ("ans", "all"):
        for subset_name, labels in (("14", LABELS), ("13", FINDING_LABELS)):
            tp = sum(s[f"tp|{lab}"] for lab in labels)
            fp = sum(s[f"fp|{lab}"] for lab in labels)
            fn = sum(s[f"fn_{mode}|{lab}"] for lab in labels)
            m[f"micro_p_{subset_name}_{mode}"] = _safe_div(tp, tp + fp)
            m[f"micro_r_{subset_name}_{mode}"] = _safe_div(tp, tp + fn)
            m[f"micro_f1_{subset_name}_{mode}"] = _safe_div(2 * tp, 2 * tp + fp + fn)
            f1s, sup = [], []
            for lab in labels:
                tpl, fpl, fnl = s[f"tp|{lab}"], s[f"fp|{lab}"], s[f"fn_{mode}|{lab}"]
                f1s.append(_safe_div(2 * tpl, 2 * tpl + fpl + fnl))
                sup.append(np.asarray(s[f"sup_{mode}|{lab}"], dtype=float) > 0)
            f1s, sup = np.stack(f1s), np.stack(sup)
            m[f"macro_f1_{subset_name}_{mode}"] = _safe_div(np.where(sup, np.nan_to_num(f1s), 0).sum(0), sup.sum(0))
    for name in ("X", "U", "Q", "strict"):
        m[f"halluc_{name}_finding_rate"] = _safe_div(s[f"n_{name}"], s["n_out_pos"])
        m[f"halluc_{name}_study_rate_ans"] = _safe_div(s[f"has_{name}"], A)
        m[f"halluc_{name}_study_rate_all"] = _safe_div(s[f"has_{name}"], N)
        m[f"n_{name}"] = np.asarray(s[f"n_{name}"], dtype=float)
    m["copied_U_finding_rate"] = _safe_div(s["n_copied_U"], s["n_out_pos"])
    m["copied_equals_unsupported"] = (np.asarray(s["n_copied_U"]) == np.asarray(s["n_U"])).astype(float)
    m["n_out_pos"] = np.asarray(s["n_out_pos"], dtype=float)
    for mode in ("ans", "all"):
        stats = np.stack([np.asarray(s[f"bleu_{mode}_{c}"], dtype=float) for c in range(10)], axis=-1)
        bleu = bleu_from_stats(stats)
        for k in range(4):
            m[f"bleu{k + 1}_{mode}"] = bleu[..., k]
        m[f"rouge_l_{mode}"] = _safe_div(s[f"rouge_{mode}"], A if mode == "ans" else N)
    return m


def per_label_table(stats: pd.DataFrame, mode: str = "ans") -> pd.DataFrame:
    rows = []
    for lab in LABELS:
        tp, fp, fn = stats[f"tp|{lab}"].sum(), stats[f"fp|{lab}"].sum(), stats[f"fn_{mode}|{lab}"].sum()
        rows.append({"label": lab, "support": int(stats[f"sup_{mode}|{lab}"].sum()), "tp": int(tp), "fp": int(fp), "fn": int(fn),
                     "precision": tp / (tp + fp) if tp + fp else np.nan, "recall": tp / (tp + fn) if tp + fn else np.nan,
                     "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
                     "unsupported_outputs": int(stats[f"U|{lab}"].sum()) if f"U|{lab}" in stats else np.nan})
    return pd.DataFrame(rows)
