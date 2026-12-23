"""Plotly figure builders. Pure functions of saved data; no Streamlit.

Colour follows the entity, never its rank: each condition keeps one hue on every chart, taken from
the reference categorical palette's light-surface steps. The naive / gated pair (C1, C2) uses the
first and third slots, which validate as distinct under every colour-vision deficiency; baselines
are greys. Text stays in text inks; grids and axes are recessive. Low-contrast hues always carry a
direct value label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from src.utils.compat import zip_strict

# Surfaces and inks (light theme)
SURFACE = "#ffffff"
PANEL = "#ffffff"
INK = "#0b1f3a"
INK_2 = "#42526b"
INK_3 = "#71819a"
GRID = "#edf1f5"
AXIS = "#d5dde8"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"

# Reference categorical palette, light steps, fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COND_COLOR = {"C1": SERIES[0], "C2": SERIES[2], "A": SERIES[1], "B": SERIES[6],
              "B1": "#9aa5b5", "B2": "#b9c2ce", "oracle@K": "#7b8798", "B3": "#33415c"}
NEUTRAL = "#b9c2ce"
TEAL = "#0d7f7a"
# probability bands (relative to the frozen gate thresholds)
BAND = {"high": "#0d7f7a", "mid": "#5fb8b3", "low": "#b9c2ce", "off": "#dfe5ec"}

METRIC_LABELS = {
    "micro_p_14_ans": "Clinical micro-precision, 14 labels (answered)",
    "micro_r_14_ans": "Clinical micro-recall, 14 labels (answered)",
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
        height=height, margin=dict(l=8, r=16, t=44 if title else 12, b=8),
        title=dict(text=title, font=dict(size=14, color=INK, family="Manrope, Inter, sans-serif"), x=0, xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=INK_2),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=AXIS, font=dict(color=INK, size=12, family=FONT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK_2), bgcolor="rgba(0,0,0,0)"),
        **{"bargap": 0.38, **kw},
    )
    fig.update_xaxes(automargin=True, gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_3), title_font=dict(color=INK_2, size=12))
    fig.update_yaxes(automargin=True, gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=INK_2), title_font=dict(color=INK_2, size=12))
    return fig


def naive_vs_gated(long: pd.DataFrame, metrics: list[str], conds: tuple[str, str] = ("C1", "C2")) -> go.Figure:
    """Dot-and-whisker comparison of two conditions across several [0, 1] metrics (95% bootstrap CIs)."""
    labels = {"halluc_U_study_rate_ans": "Unsupported findings", "halluc_X_study_rate_ans": "Explicit contradictions",
              "micro_f1_14_ans": "Clinical micro-F1", "macro_f1_14_ans": "Clinical macro-F1", "coverage": "Coverage",
              "rouge_l_ans": "ROUGE-L", "bleu4_ans": "BLEU-4"}
    fig = go.Figure()
    offs = {conds[0]: -0.16, conds[1]: 0.16}
    ys = {m: i for i, m in enumerate(metrics)}
    for c in conds:
        d = long[(long.condition == c) & long.metric.isin(metrics)].set_index("metric").reindex(metrics)
        y = [ys[m] + offs[c] for m in metrics]
        col = COND_COLOR[c]
        fig.add_trace(go.Scatter(
            x=d.value, y=y, mode="markers", name={"C1": "C1 · naive top-1", "C2": "C2 · pathology-gated"}.get(c, c),
            marker=dict(size=11, color=col, line=dict(color="#fff", width=2)),
            error_x=dict(type="data", array=(d.hi - d.value).fillna(0), arrayminus=(d.value - d.lo).fillna(0), color=col, thickness=1.6, width=0),
            customdata=np.stack([[labels.get(m, m) for m in metrics], d.lo, d.hi], axis=1),
            hovertemplate=f"<b>{c}</b> · %{{customdata[0]}}<br>%{{x:.3f}} [95% CI %{{customdata[1]:.3f}}, %{{customdata[2]:.3f}}]<extra></extra>",
            cliponaxis=False,
        ))
        for yy, v, h in zip_strict(y, d.value, d.hi.fillna(d.value)):
            fig.add_annotation(x=max(h, v), y=yy, text=f"{v:.3f}", showarrow=False, xanchor="left", xshift=6,
                               font=dict(color=INK, size=11))
    fig.update_yaxes(tickvals=list(ys.values()), ticktext=[labels.get(m, m) for m in metrics], autorange="reversed",
                     showgrid=False, range=[len(metrics) - 0.5, -0.5])
    fig.update_xaxes(range=[0, 1.1], tickvals=[0, .2, .4, .6, .8, 1], tickformat=".1f", title="Value (95% study-level bootstrap CI)")
    for i in range(len(metrics)):
        if i % 2 == 0:
            fig.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor="#f7f9fb", line_width=0, layer="below")
    return base_layout(fig, height=70 + 58 * len(metrics))


def mini_injection(inj: pd.DataFrame, metric: str = "halluc_U_study_rate_ans") -> go.Figure:
    """Compact stress-test lines for C1 vs C2 with CI bands and direct end labels."""
    fig = go.Figure()
    for c in ("C1", "C2"):
        d = inj[inj.condition == c].sort_values("rate")
        x = d.rate * 100
        col = COND_COLOR[c]
        if f"{metric}_lo" in d:
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[d[f"{metric}_hi"], d[f"{metric}_lo"][::-1]], fill="toself", mode="lines",
                                     fillcolor=_rgba(col, 0.13), line=dict(width=0), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=d[metric], name=c, mode="lines+markers", line=dict(color=col, width=2),
                                 marker=dict(size=8, color=col, line=dict(color="#fff", width=2)), showlegend=False,
                                 hovertemplate=f"<b>{c}</b> · %{{x:.0f}}% injected<br>%{{y:.3f}}<extra></extra>"))
        fig.add_annotation(x=float(x.iloc[-1]), y=float(d[metric].iloc[-1]), text=f"<b>{c}</b> {d[metric].iloc[-1]:.3f}",
                           showarrow=False, xanchor="left", xshift=8, font=dict(color=INK, size=11))
    fig.update_xaxes(title="Injected mismatched reports (%)", tickvals=[0, 25, 50], ticksuffix="%", range=[-3, 62])
    fig.update_yaxes(title=METRIC_LABELS.get(metric, metric).replace(" (answered)", ""), rangemode="tozero")
    return base_layout(fig, height=290, hovermode="x unified")


def condition_bars(df: pd.DataFrame, metric: str, order: list[str]) -> go.Figure:
    """Horizontal bars, one per condition, with 95% bootstrap CI whiskers."""
    d = df[df.metric == metric].set_index("condition").reindex([c for c in order if c in set(df.condition)])
    d = d.dropna(subset=["value"])
    lo = (d.value - d.lo).fillna(0).clip(lower=0)
    hi = (d.hi - d.value).fillna(0).clip(lower=0)
    fig = go.Figure(go.Bar(
        y=d.index, x=d.value, orientation="h",
        marker=dict(color=[COND_COLOR.get(c, NEUTRAL) for c in d.index], line=dict(width=0), cornerradius=4),
        error_x=dict(type="data", array=hi, arrayminus=lo, color=INK_3, thickness=1.4, width=4),
        customdata=np.stack([d.lo.fillna(np.nan), d.hi.fillna(np.nan)], axis=1),
        hovertemplate="<b>%{y}</b><br>%{x:.3f}  [95% CI %{customdata[0]:.3f}, %{customdata[1]:.3f}]<extra></extra>",
    ))
    # Value labels sit just past the CI whisker so they never collide with it.
    right = (d.hi.fillna(d.value)).clip(lower=d.value)
    span = float(right.max()) if len(right) else 1.0
    for cond, v, r in zip_strict(d.index, d.value, right):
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
        marker=dict(size=11, color=COND_COLOR.get(comparison.split("-")[0], NEUTRAL), line=dict(color="#fff", width=2)),
        error_x=dict(type="data", array=d.hi - d["diff"], arrayminus=d["diff"] - d.lo, color=INK_2, thickness=1.5, width=6),
        customdata=np.stack([d.lo, d.hi], axis=1),
        hovertemplate="<b>%{y}</b><br>Δ %{x:+.3f}  [95% CI %{customdata[0]:+.3f}, %{customdata[1]:+.3f}]<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title=f"Paired difference {comparison.replace('-', ' − ')}", zeroline=False)
    return base_layout(fig, height=80 + 46 * len(d), showlegend=False)


def per_label_f1(pl: pd.DataFrame, conditions: list[str], rare: set[str]) -> go.Figure:
    labels = list(dict.fromkeys(pl.label))
    fig = go.Figure()
    for c in conditions:
        d = pl[pl.condition == c].set_index("label").reindex(labels)
        fig.add_trace(go.Bar(
            name=c, x=[f"{lab}{' *' if lab in rare else ''}" for lab in labels], y=d.f1,
            marker=dict(color=COND_COLOR.get(c, NEUTRAL), line=dict(color="#fff", width=2), cornerradius=3),
            customdata=np.stack([d.support, d.tp, d.fp, d.fn], axis=1),
            hovertemplate=f"<b>{c}</b> · %{{x}}<br>F1 %{{y:.3f}}<br>support %{{customdata[0]}} · TP %{{customdata[1]}} · FP %{{customdata[2]}} · FN %{{customdata[3]}}<extra></extra>",
        ))
    fig.update_layout(barmode="group", bargroupgap=0.08)
    fig.update_yaxes(title="Clinical F1 (answered studies)", rangemode="tozero")
    fig.update_xaxes(tickangle=-35)
    return base_layout(fig, height=430)


def auroc_bars(cl: pd.DataFrame, threshold: float) -> go.Figure:
    d = cl.sort_values("val_auroc", na_position="first")
    color = [TEAL if g else NEUTRAL for g in d.gate_active.fillna(False)]
    fig = go.Figure(go.Bar(
        y=d.label, x=d.val_auroc.fillna(0), orientation="h",
        marker=dict(color=color, cornerradius=4),
        customdata=np.stack([d.val_pos, d.val_neg, d.train_pos, d.train_neg, d.status.astype(str)], axis=1),
        text=[f"{v:.2f}" if v == v else "no classifier" for v in d.val_auroc], textposition="outside", textfont=dict(color=INK),
        hovertemplate="<b>%{y}</b><br>val AUROC %{x:.3f}<br>val POS %{customdata[0]} · NEG %{customdata[1]}<br>train POS %{customdata[2]} · NEG %{customdata[3]}<br>%{customdata[4]}<extra></extra>",
        cliponaxis=False,
    ))
    fig.add_vline(x=threshold, line=dict(color=INK_2, width=1.2, dash="dash"),
                  annotation=dict(text=f"gate threshold {threshold:.2f}", font=dict(color=INK_2, size=11), yanchor="bottom"))
    fig.add_vline(x=0.5, line=dict(color=AXIS, width=1, dash="dot"))
    fig.update_xaxes(range=[0, 1.08], title="Validation AUROC (teal = used by the gate)")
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
                                 marker=dict(size=9, color=col, line=dict(color="#fff", width=2)),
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
            line=dict(color=col, width=2), marker=dict(size=10, color=col, line=dict(color="#fff", width=2)),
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
            marker=dict(size=8 if s != "C1" else 13, color=COND_COLOR[s], opacity=0.75, line=dict(color="#fff", width=1.5),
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
                               line=dict(color=COND_COLOR["B3"], width=2), marker=dict(size=9, line=dict(color="#fff", width=2)),
                               hovertemplate="K=%{x}<br>unsupported %{y:.3f}<extra></extra>"))
    if c1_value is not None:
        fig.add_hline(y=float(c1_value), line=dict(color=COND_COLOR["C1"], dash="dash", width=1.5),
                      annotation=dict(text="C1 (naive top-1)", font=dict(color=INK_2, size=11)))
    fig.update_xaxes(title="Candidates available (K)", type="category")
    fig.update_yaxes(title="Unsupported-finding study rate", rangemode="tozero")
    return base_layout(fig, height=330)


def band(p: float, active: bool, tau_pos: float, tau_abn: float) -> str:
    if p != p or not active:
        return "off"
    return "high" if p > tau_abn else "low" if p < tau_pos else "mid"


def probability_bars(probs: dict[str, float], active: set[str], auroc: dict[str, float], tau_pos: float, tau_abn: float) -> go.Figure:
    """All 14 probabilities, sorted high to low; colour encodes the band relative to the frozen gate thresholds."""
    items = sorted(probs.items(), key=lambda kv: -1 if kv[1] != kv[1] else kv[1], reverse=True)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    bands = [band(v, lab in active, tau_pos, tau_abn) for lab, v in items]
    names = {"high": f"above τ_abn ({tau_abn:g})", "mid": "between thresholds", "low": f"below τ_pos ({tau_pos:g})", "off": "not used by the gate"}
    txt = ["no classifier" if v != v else f"{v:.2f}" for v in vals]
    fig = go.Figure(go.Bar(
        y=labels, x=[0 if v != v else v for v in vals], orientation="h", text=txt, textposition="outside",
        textfont=dict(color=INK, size=11), marker=dict(color=[BAND[b] for b in bands], cornerradius=4), cliponaxis=False,
        customdata=[[names[b], auroc.get(lab, float("nan"))] for lab, b in zip_strict(labels, bands)],
        hovertemplate="<b>%{y}</b><br>p = %{x:.3f} · %{customdata[0]}<br>val AUROC %{customdata[1]:.2f}<extra></extra>",
    ))
    for x, name in ((tau_pos, f"τ_pos {tau_pos:g}"), (tau_abn, f"τ_abn {tau_abn:g}")):
        fig.add_vline(x=x, line=dict(color=INK_3, dash="dot", width=1.2),
                      annotation=dict(text=name, font=dict(color=INK_3, size=10), yanchor="bottom", y=1, yref="paper"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[0, 1.13], tickformat=".1f", title="Predicted probability (not calibrated to prevalence)")
    return base_layout(fig, height=470, showlegend=False, bargap=0.3)


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{a})"
