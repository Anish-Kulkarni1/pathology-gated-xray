"""Publication-quality figures (matplotlib, headless). Every figure is generated from saved results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PALETTE = {"B1": "#9e9e9e", "B2": "#bdbdbd", "B3": "#6a3d9a", "C1": "#1f78b4", "C2": "#e31a1c", "A": "#ff7f00", "B": "#33a02c",
           "oracle@K": "#cab2d6"}
plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "legend.frameon": False})


def _save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"))
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def classifier_auroc(per_label: pd.DataFrame, out: Path, min_auroc: float) -> None:
    df = per_label.copy()
    df["val_auroc"] = df["val_auroc"].astype(float)
    df = df.sort_values("val_auroc", na_position="first")
    fig, ax = plt.subplots(figsize=(6, 4.2))
    colors = ["#e31a1c" if a else "#9e9e9e" for a in df["gate_active"]]
    y = np.arange(len(df))
    ax.barh(y, df["val_auroc"].fillna(0), color=colors)
    ax.axvline(0.5, color="k", lw=0.8, ls=":")
    ax.axvline(min_auroc, color="#e31a1c", lw=0.8, ls="--", label=f"gate threshold ({min_auroc})")
    ax.set_yticks(y, [f"{lab}  (val pos={int(p)})" for lab, p in zip(df["label"], df["val_used_pos"], strict=True)])
    for yi, (a, s) in enumerate(zip(df["val_auroc"], df["status"], strict=True)):
        if np.isnan(a):
            ax.text(0.01, yi, "no classifier: " + str(s)[:40], va="center", fontsize=7, color="#555")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Validation AUROC (logistic regression on frozen BiomedCLIP study embeddings)")
    ax.set_title("Per-label classifier performance (red = gate-active)")
    ax.legend(loc="lower right")
    _save(fig, out)


def condition_bars(metrics: dict[str, dict], keys: list[tuple[str, str]], conditions: list[str], out: Path, title: str) -> None:
    fig, axes = plt.subplots(1, len(keys), figsize=(3.0 * len(keys), 3.4))
    axes = np.atleast_1d(axes)
    for ax, (key, label) in zip(axes, keys, strict=True):
        vals, lo, hi, cols = [], [], [], []
        for c in conditions:
            m = metrics[c][key]
            vals.append(m["value"])
            lo.append(m["value"] - m["ci_low"] if m["ci_low"] is not None else 0)
            hi.append(m["ci_high"] - m["value"] if m["ci_high"] is not None else 0)
            cols.append(PALETTE.get(c.split("@")[0] if c.startswith("oracle") else c, "#444"))
        x = np.arange(len(conditions))
        ax.bar(x, np.nan_to_num(vals), yerr=[np.nan_to_num(lo), np.nan_to_num(hi)], color=cols, capsize=2)
        ax.set_xticks(x, conditions, rotation=45, ha="right")
        ax.set_title(label, fontsize=9)
    fig.suptitle(title, fontsize=10)
    _save(fig, out)


def risk_coverage(points: pd.DataFrame, out: Path, title: str) -> None:
    """points: columns condition, coverage, halluc (study-level unsupported, answered), optional label."""
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for cond, g in points.groupby("condition"):
        g = g.sort_values("coverage")
        ax.plot(g["coverage"], g["halluc"], marker="o", ms=3, lw=1, label=cond, color=PALETTE.get(cond, None))
    ax.set_xlabel("Coverage (fraction of studies answered)")
    ax.set_ylabel("Study-level unsupported-finding rate (answered)")
    ax.set_title(title)
    ax.legend()
    _save(fig, out)


def injection_curves(df: pd.DataFrame, out: Path, metric: str, ylabel: str) -> None:
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    for cond, g in df.groupby("condition"):
        g = g.sort_values("rate")
        ax.errorbar(g["rate"] * 100, g[metric], yerr=[g[metric] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[metric]],
                    marker="o", ms=3, capsize=2, label=cond, color=PALETTE.get(cond, None))
    ax.set_xlabel("Injected mismatch rate (%)")
    ax.set_ylabel(ylabel)
    ax.set_title("Controlled mismatch injection (test)")
    ax.legend()
    _save(fig, out)


def heatmap(grid: pd.DataFrame, x: str, y: str, value: str, out: Path, title: str) -> None:
    piv = grid.pivot_table(index=y, columns=x, values=value, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    im = ax.imshow(piv.to_numpy(), aspect="auto", cmap="viridis", origin="lower")
    ax.set_xticks(range(len(piv.columns)), [f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index)), [f"{c:g}" for c in piv.index])
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    for (i, j), v in np.ndenumerate(piv.to_numpy()):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="w")
    fig.colorbar(im, ax=ax, label=value)
    ax.set_title(title, fontsize=9)
    ax.grid(False)
    _save(fig, out)


def per_label_f1(tables: dict[str, pd.DataFrame], out: Path, rare_min: int) -> None:
    conds = list(tables)
    labels = tables[conds[0]]["label"].tolist()
    support = tables[conds[0]].set_index("label")["support"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w = 0.8 / len(conds)
    x = np.arange(len(labels))
    for k, c in enumerate(conds):
        ax.bar(x + k * w - 0.4 + w / 2, tables[c]["f1"].fillna(0), width=w, label=c, color=PALETTE.get(c, None))
    ax.set_xticks(x, [f"{lab}{'*' if support[lab] < rare_min else ''}\n(n={support[lab]})" for lab in labels], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("Clinical F1 (answered studies)")
    ax.set_title(f"Per-label clinical F1 on test (* = fewer than {rare_min} reference positives)")
    ax.legend(ncol=len(conds), fontsize=7)
    _save(fig, out)
