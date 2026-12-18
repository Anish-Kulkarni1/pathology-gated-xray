"""Manual validation workflow for the rule-based labeler.

Sampling design (train+val reports only, fixed seed):

* **Group S** (``n_uniform``, default 35): uniform random sample of all train+val reports. The ONLY
  population-representative estimate.
* **Group E** (``n_enriched``, default 15): uniform sample from train+val reports NOT in S where the
  labeler predicts POS or UNC for at least one rare label (train+val prevalence < ``rare_prevalence``).
  A targeted error-analysis sample; biased by design because selection depends on labeler output.

The two groups are reported separately and are never pooled or reweighted: E's sampling frame
overlaps S's, so they are not mutually exclusive strata.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.data.schema import LABELS, NEG, POS, UNC, parse_state, state_name

GROUP_S, GROUP_E = "S", "E"
GROUP_DESCRIPTIONS = {
    GROUP_S: "uniform random sample (population-representative estimate)",
    GROUP_E: "targeted error-analysis sample, not a population estimate",
}


def select_annotation_sample(
    uids: list[str], states: np.ndarray, n_uniform: int, n_enriched: int, rare_prevalence: float, seed: int
) -> pd.DataFrame:
    """Return a DataFrame (uid, group) with disjoint groups S and E."""
    uids = list(map(str, uids))
    rng = np.random.default_rng(seed)
    n = len(uids)
    order = np.argsort(uids)
    s_idx = rng.choice(n, size=min(n_uniform, n), replace=False)
    s_set = {order[i] for i in s_idx}
    filled = np.nan_to_num(states, nan=-9.0)
    prevalence = np.mean(filled == POS, axis=0)
    rare = (prevalence < rare_prevalence) & (np.array(LABELS) != "No Finding")
    flagged = np.any(((filled == POS) | (filled == UNC))[:, rare], axis=1) if rare.any() else np.zeros(n, bool)
    pool = [i for i in order if flagged[i] and i not in s_set]
    e_pick = list(rng.choice(pool, size=min(n_enriched, len(pool)), replace=False)) if pool else []
    rows = [{"uid": uids[i], "group": GROUP_S} for i in sorted(s_set, key=lambda i: uids[i])]
    rows += [{"uid": uids[i], "group": GROUP_E} for i in sorted(e_pick, key=lambda i: uids[i])]
    return pd.DataFrame(rows)


def build_template(sample: pd.DataFrame, report_text: dict[str, str]) -> pd.DataFrame:
    """Annotation CSV template: uid, group, report_text, one empty column per label, notes."""
    df = sample.copy()
    df["report_text"] = df["uid"].map(report_text)
    for lab in LABELS:
        df[lab] = ""
    df["notes"] = ""
    return df


def read_annotations(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return (complete rows with parsed codes, list of problems). A row is complete if all 14 cells are valid."""
    problems: list[str] = []
    keep = []
    codes = []
    for _, row in df.iterrows():
        try:
            parsed = [parse_state(row[lab]) for lab in LABELS]
        except (ValueError, KeyError) as exc:
            if any(str(row.get(lab, "")).strip() for lab in LABELS):
                problems.append(f"uid {row['uid']}: {exc}")
            continue
        keep.append(row[["uid", "group"]].to_dict())
        codes.append(parsed)
    out = pd.DataFrame(keep)
    if codes:
        out[LABELS] = np.array(codes, dtype=float)
    return out, problems


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def labeler_metrics(gold: np.ndarray, pred: np.ndarray, min_support: int = 3) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Per-label POS-class precision/recall/F1 + error-type counts; 4x4 state confusion per label.

    Must be called on ONE group at a time (S or E); pooling is refused upstream.
    """
    g = np.nan_to_num(gold, nan=-9.0)
    p = np.nan_to_num(pred, nan=-9.0)
    rows, conf_rows = [], []
    for j, lab in enumerate(LABELS):
        gp, pp = g[:, j] == POS, p[:, j] == POS
        tp, fp, fn = int(np.sum(gp & pp)), int(np.sum(~gp & pp)), int(np.sum(gp & ~pp))
        support = int(gp.sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        enough = support >= min_support
        f1 = (2 * prec * rec / (prec + rec) if (prec + rec) else 0.0) if enough and not (math.isnan(prec) or math.isnan(rec)) else float("nan")
        neg_err = int(np.sum((g[:, j] == NEG) & (p[:, j] == POS)) + np.sum((g[:, j] == POS) & (p[:, j] == NEG)))
        unc_err = int(np.sum((g[:, j] == UNC) & np.isin(p[:, j], [POS, NEG])) + np.sum((p[:, j] == UNC) & np.isin(g[:, j], [POS, NEG])))
        p_lo, p_hi = wilson_ci(tp, tp + fp)
        r_lo, r_hi = wilson_ci(tp, tp + fn)
        rows.append({"label": lab, "support_pos": support, "tp": tp, "fp": fp, "fn": fn,
                     "precision": prec, "precision_ci_low": p_lo, "precision_ci_high": p_hi,
                     "recall": rec, "recall_ci_low": r_lo, "recall_ci_high": r_hi,
                     "f1": f1, "f1_note": "" if enough else "insufficient support",
                     "negation_errors": neg_err, "uncertainty_errors": unc_err})
        for gs in ("POS", "NEG", "UNC", "UNM"):
            for ps in ("POS", "NEG", "UNC", "UNM"):
                n = int(np.sum([(state_name(a) == gs) and (state_name(b) == ps) for a, b in zip(gold[:, j], pred[:, j], strict=True)]))
                conf_rows.append({"label": lab, "gold": gs, "pred": ps, "count": n})
    per_label = pd.DataFrame(rows)
    summary = {"n_reports": int(len(gold)), "total_fp": int(per_label["fp"].sum()), "total_fn": int(per_label["fn"].sum()),
               "total_negation_errors": int(per_label["negation_errors"].sum()),
               "total_uncertainty_errors": int(per_label["uncertainty_errors"].sum())}
    return per_label, pd.DataFrame(conf_rows), summary


def metrics_by_group(annotated: pd.DataFrame, predicted: dict[str, np.ndarray], min_support: int, pool: bool = False) -> dict[str, Any]:
    """Compute metrics separately for each group. ``pool=True`` is refused by design."""
    if pool:
        raise ValueError("Groups S and E must not be pooled or reweighted (non-exclusive sampling frames).")
    out: dict[str, Any] = {}
    for grp in (GROUP_S, GROUP_E):
        sub = annotated[annotated["group"] == grp]
        if sub.empty:
            continue
        gold = sub[LABELS].to_numpy(dtype=float)
        pred = np.stack([predicted[u] for u in sub["uid"]])
        per_label, conf, summary = labeler_metrics(gold, pred, min_support)
        summary["description"] = GROUP_DESCRIPTIONS[grp]
        out[grp] = {"per_label": per_label, "confusion": conf, "summary": summary}
    return out
