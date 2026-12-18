"""Streamlit presentation layer: theme CSS, reusable components and cached loaders."""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import streamlit as st

from . import artifacts as art
from .paths import Paths, get_paths

CSS = """
<style>
:root{--navy-0:#0b1424;--navy-1:#101c33;--navy-2:#16243f;--line:rgba(159,176,200,.16);
--ink:#e6edf7;--ink-2:#9fb0c8;--ink-3:#6f819b;--accent:#4f9cf7;--warn:#f2b84b;--bad:#f07272;--good:#3fcf8e;}
html,body,[class*="css"]{font-family:Inter,-apple-system,"Segoe UI",Roboto,sans-serif;}
.block-container{padding-top:2.2rem;max-width:1320px;}
h1,h2,h3{letter-spacing:-.01em;color:var(--ink);}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1830 0%,#0a1222 100%);border-right:1px solid var(--line);}
.rad-brand{display:flex;align-items:center;gap:.65rem;margin:.2rem 0 1rem 0}
.rad-logo{width:38px;height:38px;border-radius:10px;display:grid;place-items:center;font-weight:800;color:#fff;
background:radial-gradient(circle at 30% 30%,#5aa8ff,#1f5fbf 70%);box-shadow:0 0 0 1px rgba(255,255,255,.08),0 6px 18px rgba(31,95,191,.35)}
.rad-name{font-weight:750;font-size:1.15rem;color:var(--ink);line-height:1}
.rad-sub{font-size:.72rem;color:var(--ink-3);letter-spacing:.06em;text-transform:uppercase}
.rad-hero{padding:1.25rem 1.4rem;border-radius:16px;border:1px solid var(--line);
background:radial-gradient(1200px 300px at 0% 0%,rgba(79,156,247,.18),transparent 60%),linear-gradient(180deg,#111f3a,#0d1830);margin-bottom:1.1rem}
.rad-eyebrow{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);font-weight:650}
.rad-title{font-size:1.75rem;font-weight:760;color:var(--ink);margin:.25rem 0 .35rem 0;line-height:1.2}
.rad-lede{color:var(--ink-2);font-size:.98rem;max-width:920px}
.rad-card{background:linear-gradient(180deg,#132341,#0f1b33);border:1px solid var(--line);border-radius:14px;padding:.95rem 1.05rem;height:100%}
.rad-card{word-break:normal;overflow-wrap:normal;hyphens:manual}
.rad-card .k{font-size:.7rem;line-height:1.25;color:var(--ink-3);text-transform:uppercase;letter-spacing:.07em;font-weight:600}
.rad-card .v{font-size:clamp(1.15rem,2.1vw,1.65rem);white-space:nowrap;font-weight:740;color:var(--ink);margin-top:.2rem;font-variant-numeric:tabular-nums}
.rad-card .ci{font-size:.78rem;color:var(--ink-2);font-variant-numeric:tabular-nums}
.rad-card .s{font-size:.8rem;color:var(--ink-2);margin-top:.35rem}
.rad-card.accent{border-color:rgba(79,156,247,.45);box-shadow:inset 0 0 0 1px rgba(79,156,247,.12)}
.rad-note{border-left:3px solid var(--accent);background:rgba(79,156,247,.07);padding:.7rem .9rem;border-radius:0 10px 10px 0;color:var(--ink-2);font-size:.9rem;margin:.4rem 0 .9rem 0}
.rad-note.warn{border-left-color:var(--warn);background:rgba(242,184,75,.07)}
.rad-note b{color:var(--ink)}
.rad-disclaimer{font-size:.76rem;color:var(--ink-3);border:1px solid var(--line);border-radius:10px;padding:.55rem .7rem;margin-top:.6rem}
.rad-src{font-size:.72rem;color:var(--ink-3);margin-top:-.2rem}
.rad-src code{font-size:.72rem;color:var(--ink-2);background:transparent}
.rad-badge{display:inline-block;padding:.12rem .5rem;border-radius:999px;font-size:.72rem;font-weight:650;letter-spacing:.03em;border:1px solid}
.rad-badge.ok{color:var(--good);border-color:rgba(63,207,142,.45);background:rgba(63,207,142,.08)}
.rad-badge.bad{color:var(--bad);border-color:rgba(240,114,114,.45);background:rgba(240,114,114,.08)}
.rad-badge.neutral{color:var(--ink-2);border-color:var(--line);background:rgba(159,176,200,.06)}
.rad-badge.sel{color:#fff;border-color:rgba(79,156,247,.7);background:rgba(79,156,247,.28)}
.rad-chip{display:inline-block;padding:.08rem .45rem;margin:.12rem .18rem .12rem 0;border-radius:6px;font-size:.74rem;border:1px solid var(--line);color:var(--ink-2)}
.rad-chip.POS{color:var(--ink);border-color:rgba(159,176,200,.55);background:rgba(159,176,200,.14);font-weight:650}
.rad-chip.UNC{border-style:dashed}
.rad-chip.NEG{color:var(--ink-3);text-decoration:line-through}
.rad-report{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.8rem;color:var(--ink-2);background:#0b1424;border:1px solid var(--line);border-radius:10px;padding:.7rem .85rem;white-space:pre-wrap}
div[data-testid="stMetric"]{background:#101c33;border:1px solid var(--line);border-radius:12px;padding:.6rem .8rem}
.stTabs [data-baseweb="tab-list"]{gap:.25rem}
.stTabs [data-baseweb="tab"]{background:transparent;border-radius:8px 8px 0 0;padding:.45rem .9rem}
[data-testid="stSidebarHeader"] img{height:2.6rem!important;max-width:100%}
</style>
"""

DISCLAIMER = ("RAD-AI is an academic research prototype built on the public IU X-Ray dataset. "
              "It is not a medical device and must not be used for diagnosis or patient care.")


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x: Any) -> str:
    return html.escape(str(x))


def hero(eyebrow: str, title: str, lede: str) -> None:
    st.markdown(f'<div class="rad-hero"><div class="rad-eyebrow">{esc(eyebrow)}</div>'
                f'<div class="rad-title">{esc(title)}</div><div class="rad-lede">{lede}</div></div>', unsafe_allow_html=True)


def card(label: str, value: str, ci: str = "", sub: str = "", accent: bool = False) -> None:
    st.markdown(f'<div class="rad-card{" accent" if accent else ""}"><div class="k">{esc(label)}</div>'
                f'<div class="v">{esc(value)}</div>{f"<div class=ci>{esc(ci)}</div>" if ci else ""}'
                f'{f"<div class=s>{sub}</div>" if sub else ""}</div>', unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="rad-note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="rad-badge {kind}">{esc(text)}</span>'


def chips(states: dict[str, str], show: tuple[str, ...] = ("POS", "UNC", "NEG")) -> str:
    out = [f'<span class="rad-chip {s}" title="{s}">{esc(lab)} · {s}</span>' for lab, s in states.items() if s in show]
    return "".join(out) or '<span class="rad-chip">no labeled findings</span>'


def source(*paths_: Any) -> None:
    p = get_paths()
    items = " · ".join(f"<code>{esc(p.rel(x) if hasattr(x, 'resolve') else x)}</code>" for x in paths_)
    st.markdown(f'<div class="rad-src">Source: {items}</div>', unsafe_allow_html=True)


def fmt_ci(v: dict | None, digits: int = 3, signed: bool = False) -> str:
    if not v:
        return ""
    f = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"95% CI [{f.format(v['ci_low'])}, {f.format(v['ci_high'])}]"


def missing(e: art.ArtifactMissing, why: str) -> None:
    st.error(f"**{why}** — required file not found: `{get_paths().rel(e.path)}`. "
             "Nothing is shown in its place; no values are estimated or invented.", icon=":material/error:")


def guarded(loader: Callable[[Paths], Any], why: str) -> Any | None:
    """Call a cached loader; on a missing artifact show an error state and return None."""
    try:
        return loader(get_paths())
    except art.ArtifactMissing as e:
        missing(e, why)
        return None


# --- cached loaders (keyed on the paths object, which is hashable) ----------------------------------
@st.cache_data(show_spinner=False)
def c_metrics(p: Paths) -> dict:
    return art.metrics(p)


@st.cache_data(show_spinner=False)
def c_injection(p: Paths):
    return art.injection(p)


@st.cache_data(show_spinner=False)
def c_val_grid(p: Paths):
    return art.val_grid(p)


@st.cache_data(show_spinner=False)
def c_sweep(p: Paths):
    return art.posthoc_sweep(p)


@st.cache_data(show_spinner=False)
def c_frozen(p: Paths) -> dict:
    return art.frozen_config(p)


@st.cache_data(show_spinner=False)
def c_summary(p: Paths) -> dict:
    return art.dataset_summary(p)


@st.cache_data(show_spinner=False)
def c_classifier_table(p: Paths):
    return art.classifier_per_label(p)


@st.cache_resource(show_spinner="Verifying the saved classifier against the frozen configuration…")
def r_classifier(p: Paths):
    from .inference import verify_classifier

    return verify_classifier(p)


@st.cache_resource(show_spinner="Building the TRAIN-only FAISS library…")
def r_demo_engine(p: Paths):
    from .retrieval_demo import DemoEngine

    model, chk = r_classifier(p)
    if model is None:
        raise RuntimeError("classifier not verified: " + "; ".join(chk.notes))
    return DemoEngine(p, model)
