"""Plotly figure builders. Pure functions of saved data; no Streamlit.

Colour follows the entity, never its rank: each condition keeps one hue on every chart (the
reference categorical palette's dark-surface steps, in its fixed order). Text stays in text inks;
grids and axes are recessive.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Surfaces and inks (dark navy theme)
SURFACE = "#0b1424"
PANEL = "#101c33"
INK = "#e6edf7"
INK_2 = "#9fb0c8"
GRID = "rgba(159,176,200,0.12)"
AXIS = "rgba(159,176,200,0.35)"

# Fixed categorical order (reference palette, dark steps). Entity -> colour, stable everywhere.
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
COND_COLOR = {"C1": SERIES[0], "C2": SERIES[1], "A": SERIES[2], "B": SERIES[3],
              "B1": "#6b7a91", "B2": "#8a97ab", "oracle@K": "#4b5b75", "B3": SERIES[6]}
NEUTRAL = "#5b6b84"

METRIC_LABELS = {
    "halluc_U_study_rate_ans": "Unsupported-finding study rate (answered)",
    "halluc_U_study_rate_all": "Unsupported-finding study rate (all N)",
    "halluc_X_study_rate_ans": "Explicit-contradiction study rate (answered)",
    "halluc_strict_study_rate_ans": "Strict (U ∪ reference-uncertain) study rate",
    "halluc_U_finding_rate": "Unsupported-finding rate (per output finding)",
    "micro_f1_14_ans": "Clinical micro-F1, 14 labels (answered)",
    "macro_f1_14_ans": "Clinical macro-F1, 14 labels (answered)",
    "micro_f1_14_all": "Clinical micro-F1, 14 labels (all N)",
    "macro_f1_14_all": "Clinical macro-F1, 14 labels (all N)",
    "coverage": "Coverage",
    "abstention_rate": "Abstention rate",
    "bleu1_ans": "BLEU-1", "bleu2_ans": "BLEU-2", "bleu3_ans": "BLEU-3", "bleu4_ans": "BLEU-4",
    "rouge_l_ans": "ROUGE-L",
}
LOWER_IS_BETTER = {"halluc_U_study_rate_ans", "halluc_U_study_rate_all", "halluc_X_study_rate_ans",
                   "halluc_strict_study_rate_ans", "halluc_U_finding_rate", "abstention_rate"}


def base_layout(fig: go.Figure, height: int = 380, title: str | None = None, **kw) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=48 if title else 16, b=8),
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, 'Segoe UI', Roboto, sans-serif", size=12, color=INK_2),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=AXIS, font=dict(color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK_2)),
        bargap=0.35, **kw,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2))
    return fig


def condition_bars(df: pd.DataFrame, metric: str, order: list[str]) -> go.Figure:
    """Horizontal bars, one per condition, with 95% bootstrap CI whiskers."""
    d = df[df.metric == metric].set_index("condition").reindex([c for c in order if c in set(df.condition)])
    d = d.dropna(subset=["value"])
    lo = (d.value - d.lo).fillna(0).clip(lower=0)
    hi = (d.hi - d.value).fillna(0).clip(lower=0)
    fig = go.Figure(go.Bar(
        y=d.index, x=d.value, orientation="h",
        marker=dict(color=[COND_COLOR.get(c, NEUTRAL) for c in d.index], line=dict(width=0), cornerradius=4),
        error_x=dict(type="data", array=hi, arrayminus=lo, color=INK_2, thickness=1.5, width=5),
        customdata=np.stack([d.lo.fillna(np.nan), d.hi.fillna(np.nan)], axis=1),
        hovertemplate="<b>%{y}</b><br>%{x:.3f}  [95% CI %{customdata[0]:.3f}, %{customdata[1]:.3f}]<extra></extra>",
    ))
    # Value labels sit just past the CI whisker so they never collide with it.
    right = (d.hi.fillna(d.value)).clip(lower=d.value)
    span = float(right.max()) if len(right) else 1.0
    for cond, v, r in zip(d.index, d.value, right, strict=True):
        fig.add_annotation(x=r + 0.02 * span, y=cond, text=f"{v:.3f}", showarrow=False, xanchor="left",
                           font=dict(color=INK, size=12))
    fig.update_xaxes(range=[0, span * 1.18])
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(rangemode="tozero", title=METRIC_LABELS.get(metric, metric))
    return base_layout(fig, height=60 + 38 * len(d))


def forest(paired: pd.DataFrame, comparison: str, metrics: list[str]) -> go.Figure:
    d = paired[(paired.comparison == comparison) & paired.metric.isin(metrics)].set_index("metric").reindex(metrics).dropna()
    labels = [METRIC_LABELS.get(m, m) for m in d.index]
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=AXIS, width=1, dash="dot"))
    fig.add_trace(go.Scatter(
        x=d["diff"], y=labels, mode="markers",
        marker=dict(size=11, color=COND_COLOR.get(comparison.split("-")[0], NEUTRAL), line=dict(color=SURFACE, width=2)),
        error_x=dict(type="data", array=d.hi - d["diff"], arrayminus=d["diff"] - d.lo, color=INK_2, thickness=1.5, width=6),
        customdata=np.stack([d.lo, d.hi], axis=1),
        hovertemplate="<b>%{y}</b><br>Δ %{x:+.3f}  [95% CI %{customdata[0]:+.3f}, %{customdata[1]:+.3f}]<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=f"Paired difference {comparison.replace('-', ' − ')} (same studies, same resamples)", zeroline=False)
    return base_layout(fig, height=80 + 46 * len(d), showlegend=False)


def per_label_f1(pl: pd.DataFrame, conditions: list[str], rare: set[str]) -> go.Figure:
    labels = list(dict.fromkeys(pl.label))
    fig = go.Figure()
    for c in conditions:
        d = pl[pl.condition == c].set_index("label").reindex(labels)
        fig.add_trace(go.Bar(
            name=c, x=[f"{lab}{' *' if lab in rare else ''}" for lab in labels], y=d.f1,
            marker=dict(color=COND_COLOR.get(c, NEUTRAL), line=dict(color=SURFACE, width=2), cornerradius=3),
            customdata=np.stack([d.support, d.tp, d.fp, d.fn], axis=1),
            hovertemplate=f"<b>{c}</b> · %{{x}}<br>F1 %{{y:.3f}}<br>support %{{customdata[0]}} · TP %{{customdata[1]}} · FP %{{customdata[2]}} · FN %{{customdata[3]}}<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_yaxes(title="Clinical F1 (answered studies)", rangemode="tozero")
    fig.update_xaxes(tickangle=-35)
    return base_layout(fig, height=430)


def auroc_bars(cl: pd.DataFrame, threshold: float) -> go.Figure:
    d = cl.sort_values("val_auroc", na_position="first")
    color = [SERIES[0] if g else NEUTRAL for g in d.gate_active.fillna(False)]
    fig = go.Figure(go.Bar(
        y=d.label, x=d.val_auroc.fillna(0), orientation="h",
        marker=dict(color=color, cornerradius=4),
        customdata=np.stack([d.val_pos, d.val_neg, d.train_pos, d.train_neg, d.status.astype(str)], axis=1),
        text=[f"{v:.2f}" if v == v else "no classifier" for v in d.val_auroc], textposition="outside", textfont=dict(color=INK),
        hovertemplate="<b>%{y}</b><br>val AUROC %{x:.3f}<br>val POS %{customdata[0]} · NEG %{customdata[1]}<br>train POS %{customdata[2]} · NEG %{customdata[3]}<br>%{customdata[4]}<extra></extra>",
        cliponaxis=False,
    ))
    fig.add_vline(x=threshold, line=dict(color=SERIES[1], width=1.5, dash="dash"),
                  annotation=dict(text=f"gate threshold {threshold:.2f}", font=dict(color=INK_2, size=11), yanchor="bottom"))
    fig.add_vline(x=0.5, line=dict(color=AXIS, width=1, dash="dot"))
    fig.update_xaxes(range=[0, 1.08], title="Validation AUROC (blue = gate-active)")
    return base_layout(fig, height=520, showlegend=False)


def injection_lines(inj: pd.DataFrame, metric: str, conditions: list[str], ci: bool = True) -> go.Figure:
    fig = go.Figure()
    for c in conditions:
        d = inj[inj.condition == c].sort_values("rate")
        if d.empty:
            continue
        x = d.rate * 100
        col = COND_COLOR.get(c, NEUTRAL)
        if ci and f"{metric}_lo" in d:
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[d[f"{metric}_hi"], d[f"{metric}_lo"][::-1]], fill="toself", mode="lines",
                                     fillcolor=_rgba(col, 0.16), line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=d[metric], name=c, mode="lines+markers", line=dict(color=col, width=2),
                                 marker=dict(size=9, color=col, line=dict(color=SURFACE, width=2)),
                                 hovertemplate=f"<b>{c}</b> · %{{x:.0f}}% injected<br>%{{y:.3f}}<extra></extra>"))
    fig.update_xaxes(title="Injected mismatch rate (%)", tickvals=[0, 25, 50])
    fig.update_yaxes(title=METRIC_LABELS.get(metric, metric), rangemode="tozero")
    return base_layout(fig, height=360, hovermode="x unified")


def tradeoff_scatter(inj: pd.DataFrame, conditions: list[str]) -> go.Figure:
    fig = go.Figure()
    for c in conditions:
        d = inj[inj.condition == c].sort_values("rate")
        col = COND_COLOR.get(c, NEUTRAL)
        fig.add_trace(go.Scatter(
            x=d.coverage, y=d.halluc_U_study_rate_ans, name=c, mode="lines+markers+text",
            text=[f"{r:.0%}" for r in d.rate], textposition="top center", textfont=dict(color=INK_2, size=11),
            line=dict(color=col, width=2), marker=dict(size=10, color=col, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>{c}</b><br>coverage %{{x:.3f}}<br>unsupported (answered) %{{y:.3f}}<extra></extra>"))
    fig.update_xaxes(title="Coverage (fraction of studies answered)")
    fig.update_yaxes(title="Unsupported-finding study rate (answered)")
    return base_layout(fig, height=380)


def val_grid_scatter(grid: pd.DataFrame, frozen: dict[str, dict]) -> go.Figure:
    fig = go.Figure()
    for s in ["C2", "A", "B", "C1"]:
        d = grid[grid.strategy == s]
        if d.empty:
            continue
        hover = d.apply(lambda r: ", ".join(f"{k}={r[k]:g}" for k in ("k", "tau_pos", "tau_abn", "theta_quantile", "alpha") if pd.notna(r.get(k))), axis=1)
        fig.add_trace(go.Scatter(
            x=d.coverage, y=d.halluc_U_study_rate_ans, mode="markers", name=s,
            marker=dict(size=8 if s != "C1" else 13, color=COND_COLOR[s], opacity=0.75, line=dict(color=SURFACE, width=1.5),
                        symbol="diamond" if s == "C1" else "circle"),
            customdata=np.stack([hover, d.micro_f1_14_ans], axis=1),
            hovertemplate=f"<b>{s}</b> %{{customdata[0]}}<br>coverage %{{x:.3f}} · unsupported %{{y:.3f}}<br>micro-F1 %{{customdata[1]:.3f}}<extra></extra>"))
    for s, v in frozen.items():
        fig.add_trace(go.Scatter(x=[v["coverage"]], y=[v["halluc_U_study_rate_ans"]], mode="markers", showlegend=False,
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=2)),
                                 hovertemplate=f"<b>{s} frozen choice</b><extra></extra>"))
    fig.update_xaxes(title="Validation coverage")
    fig.update_yaxes(title="Validation unsupported-finding study rate (answered)")
    return base_layout(fig, height=420)


def oracle_headroom(sweep: pd.DataFrame, c1_value: float | None = None) -> go.Figure:
    d = sweep[sweep.strategy == "oracle@K"].sort_values("k")
    fig = go.Figure(go.Scatter(x=d.k, y=d.halluc_U_study_rate_ans, mode="lines+markers", name="oracle@K (uses test labels)",
                               line=dict(color=COND_COLOR["B3"], width=2), marker=dict(size=9, line=dict(color=SURFACE, width=2)),
                               hovertemplate="K=%{x}<br>unsupported %{y:.3f}<extra></extra>"))
    if c1_value is not None:
        fig.add_hline(y=float(c1_value), line=dict(color=COND_COLOR["C1"], dash="dash", width=1.5),
                      annotation=dict(text="C1 (naive top-1)", font=dict(color=INK_2, size=11)))
    fig.update_xaxes(title="Candidates available (K)", type="category")
    fig.update_yaxes(title="Unsupported-finding study rate", rangemode="tozero")
    return base_layout(fig, height=330)


def probability_bars(probs: dict[str, float], active: set[str], auroc: dict[str, float], tau_pos: float, tau_abn: float) -> go.Figure:
    labels = list(probs)
    vals = [probs[lab] for lab in labels]
    color = [SERIES[0] if lab in active else NEUTRAL for lab in labels]
    txt = ["no classifier" if v != v else f"{v:.2f}" for v in vals]
    fig = go.Figure(go.Bar(
        y=labels, x=[0 if v != v else v for v in vals], orientation="h", text=txt, textposition="outside",
        textfont=dict(color=INK), marker=dict(color=color, cornerradius=4), cliponaxis=False,
        customdata=[[("gate-active" if lab in active else "not used by the gate"), auroc.get(lab, float("nan"))] for lab in labels],
        hovertemplate="<b>%{y}</b><br>p = %{x:.3f}<br>%{customdata[0]} · val AUROC %{customdata[1]:.2f}<extra></extra>",
    ))
    fig.add_vline(x=tau_pos, line=dict(color=SERIES[1], dash="dash", width=1.5),
                  annotation=dict(text=f"τ_pos {tau_pos:g}", font=dict(color=INK_2, size=11), yanchor="bottom"))
    fig.add_vline(x=tau_abn, line=dict(color=SERIES[4], dash="dash", width=1.5),
                  annotation=dict(text=f"τ_abn {tau_abn:g}", font=dict(color=INK_2, size=11), yanchor="bottom"))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.12], title="Predicted probability (balanced logistic regression; not calibrated to prevalence)")
    return base_layout(fig, height=520, showlegend=False)


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"
