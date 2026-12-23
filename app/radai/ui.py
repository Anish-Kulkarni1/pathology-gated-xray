"""Streamlit presentation layer: design tokens, CSS, icons, reusable components and cached loaders.

Visual language: light clinical-research product. Off-white canvas, white cards with hairline
borders and soft shadows, deep-navy type, teal/cyan accents. Status colours are reserved for state
(verified / warning / rejected) and always ship with an icon and a word, never colour alone.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Iterable
from typing import Any

import streamlit as st

from . import artifacts as art, theme
from .paths import Paths, get_paths
from src.utils.compat import zip_strict

# --- design tokens --------------------------------------------------------------------------------
BG = "#f5f7fa"
SURFACE = "#ffffff"
LINE = "#e3e8ef"
INK = "#0b1f3a"
INK_2 = "#42526b"
INK_3 = "#71819a"
TEAL = "#0d7f7a"
TEAL_50 = "#e7f5f4"
CYAN = "#0891b2"
GOOD = "#0f7b45"
WARN = "#9a6400"
BAD = "#b42318"

CSS = f"""
<style>
:root{{--bg:{BG};--surface:{SURFACE};--line:{LINE};--line-2:#d5dde8;--ink:{INK};--ink-2:{INK_2};--ink-3:{INK_3};
--teal:{TEAL};--teal-50:{TEAL_50};--teal-100:#cdebe9;--cyan:{CYAN};--good:{GOOD};--good-50:#ecf7f0;--warn:{WARN};--warn-50:#fdf6e7;
--bad:{BAD};--bad-50:#fdeeec;--head:Manrope,Inter,-apple-system,"Segoe UI",sans-serif;
--shadow:0 1px 2px rgba(16,24,40,.04),0 2px 6px rgba(16,24,40,.04);}}
.stApp{{background:var(--bg);}}
header[data-testid="stHeader"]{{background:transparent;}}
.stAppDeployButton,[data-testid="stAppDeployButton"]{{display:none!important;}}
button[data-testid="stBaseButton-primary"]{{background:var(--teal)!important;border-color:var(--teal)!important;box-shadow:0 1px 2px rgba(13,127,122,.25);}}
button[data-testid="stBaseButton-primary"] *,button[data-testid="stBaseButton-primary"]{{color:#fff!important;}}
button[data-testid="stBaseButton-primary"]:hover{{background:#0a6b67!important;}}
button[data-testid="stBaseButton-primary"]:disabled{{background:#b9d9d7!important;border-color:#b9d9d7!important;}}
button[data-testid="stBaseButton-secondary"]{{background:#fff;}}
.rx-gal .sum{{padding:.7rem .8rem;border-bottom:1px solid var(--line);background:#fafbfd;display:flex;flex-direction:column;gap:.35rem;min-height:136px;}}
.rx-gal .sum .ln{{display:flex;align-items:flex-start;gap:.45rem;font-size:.78rem;color:var(--ink-2);line-height:1.35;}}
.rx-gal .sum .ln b{{color:var(--ink);font-weight:650;}}
.rx-gal .sum .k{{flex:none;width:54px;font-size:.66rem;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3);font-weight:700;padding-top:.1rem;}}
.block-container{{max-width:1380px;padding-top:1.4rem;padding-bottom:3rem;}}
h1,h2,h3,h4,h5{{font-family:var(--head);color:var(--ink);letter-spacing:-.015em;}}
p,li{{color:var(--ink-2);}}

/* sidebar */
section[data-testid="stSidebar"]{{background:#fff;}}
section[data-testid="stSidebar"] .block-container{{padding-top:1rem;}}
[data-testid="stSidebarHeader"]{{padding-bottom:.4rem;}}
[data-testid="stSidebarHeader"] img{{height:2.7rem!important;max-width:100%;}}
[data-testid="stSidebarNav"] a{{border-radius:8px;margin:1px 0;padding:.42rem .6rem;}}
[data-testid="stSidebarNav"] a span{{color:var(--ink-2);font-weight:500;}}
[data-testid="stSidebarNav"] a[aria-current="page"]{{background:var(--teal-50);}}
[data-testid="stSidebarNav"] a[aria-current="page"] span{{color:var(--teal);font-weight:650;}}
[data-testid="stSidebarNav"] a:hover{{background:#f3f6f9;}}
.rx-side{{border:1px solid var(--line);border-radius:10px;padding:.65rem .75rem;margin-top:.55rem;background:#fbfcfd;}}
.rx-side .t{{font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;color:var(--ink-3);font-weight:650;margin-bottom:.35rem;}}
.rx-side .r{{display:flex;justify-content:space-between;align-items:center;font-size:.8rem;color:var(--ink-2);padding:.12rem 0;gap:.5rem;}}
.rx-side .r b{{color:var(--ink);font-weight:600;}}
.rx-side code{{font-size:.72rem;background:#eef2f6;color:var(--ink);padding:.05rem .3rem;border-radius:4px;}}
.rx-legal{{font-size:.72rem;line-height:1.45;color:var(--ink-3);margin-top:.6rem;}}

/* cards: st.container(border=True, key="card_…") */
div[class*="st-key-card_"]{{background:var(--surface);border:1px solid var(--line)!important;border-radius:12px;
box-shadow:var(--shadow);padding:1.05rem 1.15rem 1rem 1.15rem;}}
div[class*="st-key-card_"] div[data-testid="stVerticalBlockBorderWrapper"]{{border:none;}}
div[class*="st-key-flat_"]{{background:var(--surface);border:1px solid var(--line)!important;border-radius:12px;padding:.8rem 1rem;}}

/* page header */
.rx-head{{display:flex;justify-content:space-between;align-items:flex-end;gap:1.5rem;margin:.1rem 0 1.15rem 0;flex-wrap:wrap;}}
.rx-eyebrow{{display:inline-flex;align-items:center;gap:.4rem;font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;color:var(--teal);font-weight:700;}}
.rx-title{{font-family:var(--head);font-size:1.85rem;font-weight:800;color:var(--ink);letter-spacing:-.025em;line-height:1.15;margin:.3rem 0 .35rem 0;}}
.rx-sub{{color:var(--ink-2);font-size:.98rem;max-width:860px;line-height:1.5;}}
.rx-meta{{display:flex;gap:.45rem;flex-wrap:wrap;justify-content:flex-end;}}

/* section heading inside cards */
.rx-sec{{display:flex;align-items:center;gap:.55rem;margin:0 0 .65rem 0;}}
.rx-sec .ic{{width:28px;height:28px;border-radius:8px;background:var(--teal-50);color:var(--teal);display:grid;place-items:center;flex:none;}}
.rx-sec .tt{{font-family:var(--head);font-weight:700;font-size:1.02rem;color:var(--ink);line-height:1.2;}}
.rx-sec .st{{font-size:.8rem;color:var(--ink-3);line-height:1.3;}}

/* KPI */
.rx-kpi{{background:var(--surface);border:1px solid var(--line);border-radius:12px;box-shadow:var(--shadow);padding:.95rem 1.05rem;height:100%;}}
.rx-kpi.accent{{border-color:#9fd6d2;box-shadow:0 0 0 3px rgba(13,127,122,.06),var(--shadow);}}
.rx-kpi .top{{display:flex;justify-content:space-between;align-items:center;}}
.rx-kpi .k{{font-size:.74rem;color:var(--ink-3);font-weight:600;letter-spacing:.02em;}}
.rx-kpi .ic{{color:var(--teal);opacity:.9;}}
.rx-kpi .v{{font-family:var(--head);font-size:1.85rem;font-weight:800;color:var(--ink);letter-spacing:-.03em;margin:.3rem 0 .1rem 0;font-variant-numeric:tabular-nums;line-height:1.1;}}
.rx-kpi .v small{{font-size:.95rem;color:var(--ink-3);font-weight:600;letter-spacing:0;margin-left:.35rem;}}
.rx-kpi .ci{{font-size:.76rem;color:var(--ink-3);font-variant-numeric:tabular-nums;}}
.rx-kpi .f{{font-size:.8rem;color:var(--ink-2);margin-top:.5rem;padding-top:.5rem;border-top:1px dashed var(--line);}}
.rx-delta{{display:inline-flex;align-items:center;gap:.2rem;font-size:.76rem;font-weight:650;padding:.08rem .45rem;border-radius:999px;font-variant-numeric:tabular-nums;}}
.rx-delta.good{{color:var(--good);background:var(--good-50);}}
.rx-delta.bad{{color:var(--bad);background:var(--bad-50);}}
.rx-delta.flat{{color:var(--ink-2);background:#eef2f6;}}

/* key/value rows */
.rx-kv{{display:grid;grid-template-columns:1fr auto;gap:.1rem .9rem;font-size:.86rem;}}
.rx-kv .l{{color:var(--ink-3);padding:.36rem 0;border-bottom:1px solid #f0f3f7;}}
.rx-kv .x{{color:var(--ink);font-weight:600;text-align:right;padding:.36rem 0;border-bottom:1px solid #f0f3f7;font-variant-numeric:tabular-nums;}}
.rx-kv .x code{{font-size:.76rem;background:#eef2f6;color:var(--ink);padding:.05rem .3rem;border-radius:4px;}}

/* status list */
.rx-status{{display:flex;flex-direction:column;gap:.15rem;}}
.rx-status .row{{display:flex;align-items:flex-start;gap:.7rem;padding:.55rem 0;border-bottom:1px solid #f0f3f7;}}
.rx-status .row:last-child{{border-bottom:none;}}
.rx-status .ico{{width:30px;height:30px;border-radius:8px;display:grid;place-items:center;flex:none;background:#f3f6f9;color:var(--ink-2);}}
.rx-status .bd{{flex:1;min-width:0;}}
.rx-status .tt{{font-size:.87rem;font-weight:650;color:var(--ink);}}
.rx-status .dt{{font-size:.78rem;color:var(--ink-3);line-height:1.35;}}

/* badges & chips */
.rx-badge{{display:inline-flex;align-items:center;gap:.3rem;padding:.16rem .55rem;border-radius:999px;font-size:.72rem;font-weight:650;border:1px solid transparent;white-space:nowrap;}}
.rx-badge.ok{{color:var(--good);background:var(--good-50);border-color:#cfe9d9;}}
.rx-badge.bad{{color:var(--bad);background:var(--bad-50);border-color:#f6d3cf;}}
.rx-badge.warn{{color:var(--warn);background:var(--warn-50);border-color:#f2e2bd;}}
.rx-badge.neutral{{color:var(--ink-2);background:#f3f6f9;border-color:var(--line);}}
.rx-badge.teal{{color:var(--teal);background:var(--teal-50);border-color:var(--teal-100);}}
.rx-badge.sel{{color:#fff;background:var(--teal);border-color:var(--teal);}}
.rx-chip{{display:inline-flex;align-items:center;gap:.25rem;padding:.12rem .5rem;margin:.14rem .2rem .14rem 0;border-radius:6px;font-size:.74rem;border:1px solid var(--line);color:var(--ink-2);background:#fff;}}
.rx-chip.POS{{color:var(--ink);border-color:#c9d3e0;background:#f3f6f9;font-weight:650;}}
.rx-chip.UNC{{border-style:dashed;}}
.rx-chip.NEG{{color:var(--ink-3);text-decoration:line-through;}}
.rx-chip.ok{{color:var(--good);border-color:#cfe9d9;background:var(--good-50);font-weight:600;}}
.rx-chip.bad{{color:var(--bad);border-color:#f6d3cf;background:var(--bad-50);font-weight:600;}}
.rx-chip.blind{{color:var(--ink-3);border-style:dashed;}}

/* notes */
.rx-note{{display:flex;gap:.6rem;align-items:flex-start;border:1px solid #cdebe9;background:#f3fbfa;padding:.7rem .85rem;border-radius:10px;color:var(--ink-2);font-size:.86rem;line-height:1.5;margin:.25rem 0 .85rem 0;}}
.rx-note .ic{{color:var(--teal);flex:none;margin-top:.1rem;}}
.rx-note.warn{{border-color:#f2e2bd;background:#fffaf0;}}
.rx-note.warn .ic{{color:var(--warn);}}
.rx-note b{{color:var(--ink);}}

/* empty / unavailable state */
.rx-empty{{border:1.5px dashed var(--line-2);border-radius:12px;padding:1.6rem 1.2rem;text-align:center;background:#fbfcfd;}}
.rx-empty .ic{{width:44px;height:44px;border-radius:12px;background:var(--teal-50);color:var(--teal);display:grid;place-items:center;margin:0 auto .6rem auto;}}
.rx-empty.bad .ic{{background:var(--bad-50);color:var(--bad);}}
.rx-empty .tt{{font-family:var(--head);font-weight:700;color:var(--ink);font-size:1rem;}}
.rx-empty .bd{{color:var(--ink-3);font-size:.84rem;max-width:520px;margin:.3rem auto 0 auto;line-height:1.45;}}

/* probability meters */
.rx-meter{{display:grid;grid-template-columns:minmax(150px,1.1fr) 2.2fr 52px;align-items:center;gap:.7rem;padding:.3rem 0;font-size:.84rem;}}
.rx-meter .lb{{color:var(--ink);font-weight:550;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}}
.rx-meter .lb.off{{color:var(--ink-3);font-weight:450;}}
.rx-meter .tr{{position:relative;height:8px;border-radius:999px;background:#edf1f5;}}
.rx-meter .fl{{position:absolute;left:0;top:0;bottom:0;border-radius:999px;}}
.rx-meter .tk{{position:absolute;top:-3px;bottom:-3px;width:1.5px;background:#8a97ab;}}
.rx-meter .vl{{text-align:right;font-variant-numeric:tabular-nums;color:var(--ink);font-weight:650;}}
.rx-meter .vl.off{{color:var(--ink-3);font-weight:500;}}

/* retrieval candidates */
.rx-cand{{border:1px solid var(--line);border-radius:10px;padding:.75rem .85rem;margin-bottom:.6rem;background:#fff;}}
.rx-cand.sel{{border-color:#9fd6d2;box-shadow:0 0 0 3px rgba(13,127,122,.07);}}
.rx-cand.rej{{background:#fffbfb;border-color:#f3d9d6;}}
.rx-cand .hd{{display:flex;justify-content:space-between;align-items:center;gap:.5rem;margin-bottom:.4rem;}}
.rx-cand .nm{{font-weight:700;color:var(--ink);font-size:.9rem;}}
.rx-cand .nm span{{color:var(--ink-3);font-weight:500;}}
.rx-sim{{display:flex;align-items:center;gap:.45rem;font-size:.76rem;color:var(--ink-3);margin:.15rem 0 .35rem 0;}}
.rx-sim .tr{{flex:1;height:5px;border-radius:999px;background:#edf1f5;position:relative;}}
.rx-sim .fl{{position:absolute;left:0;top:0;bottom:0;border-radius:999px;background:var(--cyan);}}
.rx-sim b{{color:var(--ink);font-variant-numeric:tabular-nums;}}
.rx-why{{font-size:.8rem;color:var(--ink-2);line-height:1.45;margin-top:.35rem;}}
.rx-why .x{{color:var(--bad);font-weight:650;}}
.rx-why .o{{color:var(--good);font-weight:650;}}
.rx-out{{border-radius:10px;padding:.8rem .9rem;border:1px solid var(--line);background:#fbfcfd;}}
.rx-out.ok{{border-color:#9fd6d2;background:#f3fbfa;}}
.rx-out.abs{{border-color:#f2e2bd;background:#fffaf0;}}
.rx-out .tt{{font-family:var(--head);font-weight:700;color:var(--ink);font-size:.95rem;display:flex;align-items:center;gap:.4rem;}}
.rx-report{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.78rem;line-height:1.55;color:var(--ink-2);background:#fff;border:1px solid var(--line);border-radius:8px;padding:.65rem .75rem;white-space:pre-wrap;margin-top:.5rem;max-height:220px;overflow:auto;}}
.rx-colhead{{display:flex;align-items:center;gap:.5rem;font-family:var(--head);font-weight:800;font-size:1.05rem;color:var(--ink);margin-bottom:.15rem;}}
.rx-colhead .dot{{width:10px;height:10px;border-radius:3px;}}
.rx-colsub{{font-size:.8rem;color:var(--ink-3);margin-bottom:.7rem;}}

/* pipeline flow */
.rx-flow{{display:grid;grid-template-columns:repeat(6,1fr);gap:.6rem;}}
.rx-step{{background:#fff;border:1px solid var(--line);border-radius:10px;padding:.75rem .8rem;position:relative;box-shadow:var(--shadow);}}
.rx-step .n{{font-size:.68rem;font-weight:700;color:var(--teal);letter-spacing:.08em;}}
.rx-step .ic{{color:var(--teal);margin:.3rem 0 .25rem 0;}}
.rx-step .tt{{font-family:var(--head);font-weight:700;color:var(--ink);font-size:.9rem;line-height:1.2;}}
.rx-step .dt{{font-size:.75rem;color:var(--ink-3);line-height:1.35;margin-top:.2rem;}}
@media (max-width:1100px){{.rx-flow{{grid-template-columns:repeat(3,1fr);}}}}
@media (max-width:640px){{.rx-flow{{grid-template-columns:repeat(2,1fr);}} .rx-title{{font-size:1.5rem;}}}}

/* image frame */
.rx-img-ph{{aspect-ratio:1/1;border-radius:10px;background:repeating-linear-gradient(45deg,#f3f6f9,#f3f6f9 10px,#eef2f6 10px,#eef2f6 20px);
display:grid;place-items:center;text-align:center;color:var(--ink-3);font-size:.8rem;padding:1rem;border:1px solid var(--line);}}
[data-testid="stImage"] img{{border-radius:10px;border:1px solid var(--line);background:#0b0f14;}}

/* source caption */
.rx-src{{font-size:.72rem;color:var(--ink-3);margin-top:.35rem;}}
.rx-src code{{font-size:.7rem;color:var(--ink-2);background:#eef2f6;padding:.02rem .28rem;border-radius:4px;}}

/* widgets */
.stTabs [data-baseweb="tab-list"]{{gap:.2rem;border-bottom:1px solid var(--line);}}
.stTabs [data-baseweb="tab"]{{padding:.5rem .85rem;font-weight:550;color:var(--ink-3);}}
.stTabs [aria-selected="true"]{{color:var(--teal)!important;}}
.stTabs [data-baseweb="tab-highlight"]{{background:var(--teal);}}
[data-testid="stExpander"] details{{border-radius:10px;border-color:var(--line);background:#fff;}}
[data-testid="stFileUploaderDropzone"]{{background:#fbfcfd;border:1.5px dashed var(--line-2);border-radius:10px;}}
div[data-testid="stStatusWidget"]{{border-radius:10px;}}

/* product shell */
.rx-top{{display:flex;justify-content:space-between;align-items:center;gap:1rem;padding:.2rem 0 .9rem 0;margin-bottom:1rem;border-bottom:1px solid var(--line);flex-wrap:wrap;}}
.rx-crumb{{display:flex;align-items:center;gap:.5rem;font-size:.82rem;color:var(--ink-3);}}
.rx-crumb b{{color:var(--ink);font-weight:650;}}
.rx-casepill{{display:inline-flex;align-items:center;gap:.5rem;padding:.3rem .45rem .3rem .65rem;border:1px solid var(--line);border-radius:999px;background:#fff;font-size:.8rem;color:var(--ink-2);box-shadow:var(--shadow);}}
.rx-casepill b{{color:var(--ink);}}
.rx-h1{{font-family:var(--head);font-size:1.55rem;font-weight:800;color:var(--ink);letter-spacing:-.02em;margin:.1rem 0 .15rem 0;}}
.rx-h1sub{{color:var(--ink-3);font-size:.92rem;margin-bottom:1rem;}}

/* home hero */
.rx-hero{{border:1px solid var(--line);border-radius:16px;background:
radial-gradient(900px 260px at 100% 0%,rgba(8,145,178,.07),transparent 60%),
radial-gradient(700px 240px at 0% 100%,rgba(13,127,122,.07),transparent 60%),#fff;box-shadow:var(--shadow);padding:1.6rem 1.7rem 1.2rem 1.7rem;}}
.rx-hero .mark{{width:52px;height:52px;border-radius:14px;background:linear-gradient(135deg,#14a3a0,#0a6f86);display:grid;place-items:center;color:#fff;box-shadow:0 6px 16px rgba(10,111,134,.22);}}
.rx-hero .nm{{font-family:var(--head);font-weight:800;font-size:2.1rem;color:var(--ink);letter-spacing:-.03em;line-height:1.05;margin-top:.9rem;}}
.rx-hero .tg{{font-family:var(--head);font-weight:700;font-size:1.12rem;color:var(--teal);margin-top:.2rem;}}
.rx-hero .ds{{color:var(--ink-2);font-size:.95rem;line-height:1.55;max-width:560px;margin-top:.6rem;}}

/* gallery cards */
.rx-gal{{border:1px solid var(--line);border-radius:12px;background:#fff;overflow:hidden;box-shadow:var(--shadow);height:100%;}}
.rx-gal .im{{height:150px;background:#0b0f14;display:grid;place-items:center;color:#8a97ab;font-size:.75rem;overflow:hidden;}}
.rx-gal .im img{{width:100%;height:100%;object-fit:cover;}}
.rx-gal .im.ph{{background:repeating-linear-gradient(45deg,#f3f6f9,#f3f6f9 10px,#eef2f6 10px,#eef2f6 20px);color:var(--ink-3);}}
.rx-gal .bd{{padding:.7rem .8rem .55rem .8rem;}}
.rx-gal .tt{{font-weight:700;color:var(--ink);font-size:.9rem;}}
.rx-gal .ds{{font-size:.78rem;color:var(--ink-3);line-height:1.4;margin-top:.25rem;min-height:2.2em;}}

/* decision banner */
.rx-dec{{display:grid;grid-template-columns:1fr auto 1fr;gap:.9rem;align-items:stretch;}}
.rx-dec .side{{border:1px solid var(--line);border-radius:12px;padding:.85rem 1rem;background:#fff;}}
.rx-dec .side.bad{{border-color:#f3d9d6;background:#fffbfb;}}
.rx-dec .side.good{{border-color:#9fd6d2;background:#f3fbfa;}}
.rx-dec .side.abs{{border-color:#f2e2bd;background:#fffaf0;}}
.rx-dec .lb{{font-size:.7rem;letter-spacing:.08em;text-transform:uppercase;font-weight:700;color:var(--ink-3);display:flex;align-items:center;gap:.4rem;}}
.rx-dec .big{{font-family:var(--head);font-weight:800;font-size:1.25rem;color:var(--ink);margin:.3rem 0 .2rem 0;letter-spacing:-.01em;}}
.rx-dec .sm{{font-size:.82rem;color:var(--ink-2);line-height:1.45;}}
.rx-dec .arrow{{display:grid;place-items:center;color:var(--ink-3);}}
.rx-reason{{margin-top:.8rem;border-radius:10px;padding:.75rem .9rem;background:#0b1f3a;color:#e6edf7;font-size:.9rem;line-height:1.5;display:flex;gap:.6rem;align-items:flex-start;}}
.rx-reason b{{color:#fff;}}
.rx-reason .ic{{color:#8ff0e8;flex:none;margin-top:.1rem;}}
@media (max-width:900px){{.rx-dec{{grid-template-columns:1fr;}} .rx-dec .arrow{{transform:rotate(90deg);}}}}

/* processing steps */
.rx-steps{{display:flex;flex-direction:column;gap:.1rem;}}
.rx-steps .s{{display:flex;align-items:center;gap:.6rem;padding:.38rem 0;font-size:.85rem;color:var(--ink-2);}}
.rx-steps .d{{width:22px;height:22px;border-radius:999px;display:grid;place-items:center;flex:none;border:1.5px solid var(--line-2);color:var(--ink-3);font-size:.7rem;font-weight:700;}}
.rx-steps .s.done .d{{background:var(--teal);border-color:var(--teal);color:#fff;}}
.rx-steps .s.fail .d{{background:var(--bad);border-color:var(--bad);color:#fff;}}
.rx-steps .s.done{{color:var(--ink);}}
.rx-steps .s small{{color:var(--ink-3);margin-left:auto;font-variant-numeric:tabular-nums;}}

/* candidate table */
.rx-ctab{{width:100%;border-collapse:separate;border-spacing:0;font-size:.84rem;}}
.rx-ctab th{{text-align:left;font-size:.7rem;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-3);font-weight:700;padding:.5rem .6rem;border-bottom:1px solid var(--line);background:#fafbfd;}}
.rx-ctab td{{padding:.65rem .6rem;border-bottom:1px solid #f0f3f7;vertical-align:top;color:var(--ink-2);}}
.rx-ctab tr.rej td{{background:#fffbfb;}}
.rx-ctab tr.sel td{{background:#f3fbfa;}}
.rx-ctab td.rk{{font-family:var(--head);font-weight:800;color:var(--ink);width:44px;}}
.rx-ctab td.sm{{width:150px;}}
</style>
"""

DISCLAIMER = ("Academic research prototype built on the public IU X-Ray dataset. Not a medical device; "
              "outputs are not diagnoses and must not be used for patient care.")

# --- icons (24px stroke icons, lucide-style geometry) ---------------------------------------------
_ICON = {
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
    "image": '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/><path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/>',
    "scan": '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><path d="M7 12h10"/>',
    "alert": '<path d="m10.3 3.9-8.1 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3.1l-8-14a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "check": '<circle cx="12" cy="12" r="10"/><path d="m8 12 3 3 5-6"/>',
    "x": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6M9 9l6 6"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.5 19A2 2 0 0 0 6.3 22h11.4a2 2 0 0 0 1.8-3L14 9V3"/><path d="M7 15h10"/>',
    "git": '<circle cx="6" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="9" r="3"/><path d="M6 9v6M18 12c0 4-6 3-9 5"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "file": '<path d="M14 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V9z"/><path d="M14 3v6h6M8 13h8M8 17h5"/>',
    "tag": '<path d="M20.6 13.4 13.4 20.6a2 2 0 0 1-2.8 0L3 13V3h10l7.6 7.6a2 2 0 0 1 0 2.8z"/><circle cx="7.5" cy="7.5" r="1.5"/>',
    "gauge": '<path d="M12 14l4-4"/><path d="M3.3 19a10 10 0 1 1 17.4 0"/>',
    "zap": '<path d="M13 2 3 14h9l-1 8 10-12h-9z"/>',
    "ban": '<circle cx="12" cy="12" r="10"/><path d="m4.9 4.9 14.2 14.2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "split": '<path d="M16 3h5v5M8 3H3v5M21 3l-7 7M3 3l7 7M12 22V12"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/>',
    "brain": '<path d="M9.5 2A2.5 2.5 0 0 0 7 4.5v0A2.5 2.5 0 0 0 4.5 7 2.5 2.5 0 0 0 3 11.5 3 3 0 0 0 5 17a3 3 0 0 0 4.5 3A2.5 2.5 0 0 0 12 18V4.5A2.5 2.5 0 0 0 9.5 2z"/><path d="M14.5 2A2.5 2.5 0 0 1 17 4.5 2.5 2.5 0 0 1 19.5 7 2.5 2.5 0 0 1 21 11.5 3 3 0 0 1 19 17a3 3 0 0 1-4.5 3A2.5 2.5 0 0 1 12 18"/>',
    "text": '<path d="M4 7V4h16v3M9 20h6M12 4v16"/>',
    "play": '<circle cx="12" cy="12" r="10"/><path d="m10 8 6 4-6 4z"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m17 8-5-5-5 5M12 3v12"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
}


def icon(name: str, size: int = 16) -> str:
    body = _ICON.get(name, _ICON["info"])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{body}</svg>')


# --- primitives -------------------------------------------------------------------------------------
def inject_css() -> None:
    st.markdown(theme.remap(CSS), unsafe_allow_html=True)


def esc(x: Any) -> str:
    return html.escape(str(x))


def html_(s: str) -> None:
    st.markdown(theme.remap(s), unsafe_allow_html=True)


def card(key: str):
    """A white bordered card that can hold any Streamlit widgets."""
    return st.container(border=True, key=f"card_{key}")


def topbar(section_name: str, case=None) -> None:
    """Breadcrumb + the case currently open (if any)."""
    pill = ""
    if case is not None:
        kind = badge("live inference", "teal", "zap") if case.kind == "live" else badge("precomputed demo", "neutral", "database")
        pill = f'<div class="rx-casepill">{icon("file", 14)} <b>{esc(case.title)}</b> {kind}</div>'
    html_(f'<div class="rx-top"><div class="rx-crumb">{icon("activity", 14)} RAD-AI <span>/</span> <b>{esc(section_name)}</b></div>{pill}</div>')


def h1(title: str, sub: str = "") -> None:
    html_(f'<div class="rx-h1">{esc(title)}</div>' + (f'<div class="rx-h1sub">{sub}</div>' if sub else ""))


def steps(items) -> str:
    """items: (label, state in {'done','fail','todo'}, detail)."""
    out = []
    for i, (lab, state, det) in enumerate(items, 1):
        mark = "✓" if state == "done" else "!" if state == "fail" else str(i)
        out.append(f'<div class="s {state}"><div class="d">{mark}</div>{esc(lab)}<small>{det}</small></div>')
    return '<div class="rx-steps">' + "".join(out) + "</div>"


def page_header(eyebrow: str, title: str, subtitle: str = "", meta: Iterable[str] = (), ic: str = "activity") -> None:
    m = "".join(meta)
    html_(f'<div class="rx-head"><div><div class="rx-eyebrow">{icon(ic, 14)}{esc(eyebrow)}</div>'
          f'<div class="rx-title">{esc(title)}</div>{f"<div class=rx-sub>{subtitle}</div>" if subtitle else ""}</div>'
          f'<div class="rx-meta">{m}</div></div>')


def section(title: str, sub: str = "", ic: str = "activity") -> None:
    html_(f'<div class="rx-sec"><div class="ic">{icon(ic, 15)}</div><div><div class="tt">{esc(title)}</div>'
          f'{f"<div class=st>{sub}</div>" if sub else ""}</div></div>')


def delta(value: float, lower_is_better: bool, ci: tuple[float, float] | None = None, digits: int = 3) -> str:
    """A signed delta pill. 'good' only when the CI excludes zero in the beneficial direction."""
    if ci is not None and ci[0] <= 0 <= ci[1]:
        kind = "flat"
    elif (value < 0) == lower_is_better and value != 0:
        kind = "good"
    elif value == 0:
        kind = "flat"
    else:
        kind = "bad"
    arrow = "▼" if value < 0 else "▲" if value > 0 else "■"
    ci_s = f" [{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]" if ci else ""
    return f'<span class="rx-delta {kind}">{arrow} {value:+.{digits}f}{ci_s}</span>'


def kpi(label: str, value: str, unit: str = "", ci: str = "", foot: str = "", ic: str = "activity", accent: bool = False) -> None:
    html_(f'<div class="rx-kpi{" accent" if accent else ""}"><div class="top"><div class="k">{esc(label)}</div>'
          f'<div class="ic">{icon(ic, 16)}</div></div><div class="v">{esc(value)}{f"<small>{esc(unit)}</small>" if unit else ""}</div>'
          f'{f"<div class=ci>{ci}</div>" if ci else ""}{f"<div class=f>{foot}</div>" if foot else ""}</div>')


def kv(rows: Iterable[tuple[str, str]]) -> str:
    return '<div class="rx-kv">' + "".join(f'<div class="l">{esc(k)}</div><div class="x">{v}</div>' for k, v in rows) + "</div>"


def status_list(items: Iterable[tuple[str, str, str, str]]) -> str:
    """items: (icon, title, detail_html, badge_html)."""
    out = []
    for ic, t, d, b in items:
        out.append(f'<div class="row"><div class="ico">{icon(ic, 15)}</div><div class="bd"><div class="tt">{esc(t)}</div>'
                   f'<div class="dt">{d}</div></div><div>{b}</div></div>')
    return '<div class="rx-status">' + "".join(out) + "</div>"


def badge(text: str, kind: str = "neutral", ic: str | None = None) -> str:
    return f'<span class="rx-badge {kind}">{icon(ic, 12) if ic else ""}{esc(text)}</span>'


def chips(states: dict[str, str], show: tuple[str, ...] = ("POS", "UNC", "NEG")) -> str:
    out = [f'<span class="rx-chip {s}" title="{s}">{esc(lab)} · {s}</span>' for lab, s in states.items() if s in show]
    return "".join(out) or '<span class="rx-chip">no labelled findings</span>'


def note(text: str, warn: bool = False) -> None:
    html_(f'<div class="rx-note{" warn" if warn else ""}"><div class="ic">{icon("alert" if warn else "info", 16)}</div><div>{text}</div></div>')


def empty_state(title: str, body: str, ic: str = "info", bad: bool = False) -> None:
    html_(f'<div class="rx-empty{" bad" if bad else ""}"><div class="ic">{icon(ic, 22)}</div>'
          f'<div class="tt">{esc(title)}</div><div class="bd">{body}</div></div>')


def meters(rows: Iterable[tuple[str, float, str, bool]], ticks: Iterable[float] = ()) -> str:
    """rows: (label, value in [0,1] or NaN, colour, emphasised). Ticks mark thresholds on every track."""
    tk = "".join(f'<div class="tk" style="left:{100 * t:.1f}%"></div>' for t in ticks)
    out = []
    for lab, v, col, on in rows:
        if v != v:
            out.append(f'<div class="rx-meter"><div class="lb off">{esc(lab)}</div><div class="tr"></div>'
                       f'<div class="vl off">n/a</div></div>')
            continue
        out.append(f'<div class="rx-meter"><div class="lb{"" if on else " off"}">{esc(lab)}</div>'
                   f'<div class="tr"><div class="fl" style="width:{100 * v:.1f}%;background:{col}"></div>{tk}</div>'
                   f'<div class="vl{"" if on else " off"}">{v:.2f}</div></div>')
    return "".join(out)


def source(*paths_: Any) -> None:
    p = get_paths()
    items = " · ".join(f"<code>{esc(p.rel(x) if hasattr(x, 'resolve') else x)}</code>" for x in paths_)
    html_(f'<div class="rx-src">Source: {items}</div>')


def fmt_ci(v: dict | None, digits: int = 3, signed: bool = False) -> str:
    if not v:
        return ""
    f = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"95% CI [{f.format(v['ci_low'])}, {f.format(v['ci_high'])}]"


def missing(e: art.ArtifactMissing, why: str) -> None:
    empty_state(f"{why} unavailable", f"Required file not found: <code>{esc(get_paths().rel(e.path))}</code>. "
                "Nothing is shown in its place; no values are estimated or invented.", ic="file", bad=True)


def guarded(loader: Callable[[Paths], Any], why: str) -> Any | None:
    """Call a cached loader; on a missing artifact show an unavailable state and return None."""
    try:
        return loader(get_paths())
    except art.ArtifactMissing as e:
        missing(e, why)
        return None


def table(df, index: bool = False, pills: dict | None = None, digits: int = 3, wide: bool = False) -> None:
    """Themed HTML table (Streamlit's canvas grid cannot follow the light/dark theme).

    ``pills`` maps a column to {cell value: badge kind} so decisions read as status chips."""
    import numpy as np
    import pandas as pd

    d = df.reset_index() if index else df
    pills = pills or {}

    def cell(col, v):
        if isinstance(v, (float, np.floating)):
            t = "—" if pd.isna(v) else f"{v:.{digits}f}"
        else:
            t = "—" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
        if col in pills and t in pills[col]:
            return f'<span class="rx-badge {pills[col][t]}">{esc(t)}</span>'
        return esc(t)

    num = {c for c in d.columns if pd.api.types.is_numeric_dtype(d[c])}
    head = "".join(f'<th class="{"n" if c in num else ""}">{esc(c)}</th>' for c in d.columns)
    body = "".join("<tr>" + "".join(f'<td class="{"n" if c in num else ""}">{cell(c, v)}</td>' for c, v in zip_strict(d.columns, r))
                   + "</tr>" for r in d.itertuples(index=False))
    html_(f'<div class="rx-tablewrap{" wide" if wide else ""}"><table class="rx-table"><thead><tr>{head}</tr></thead>'
          f"<tbody>{body}</tbody></table></div>")


def plot(fig) -> None:
    st.plotly_chart(theme.figure(fig), use_container_width=True, config={"displayModeBar": False}, theme=None)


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


@st.cache_resource(show_spinner="Preparing demonstration cases from the validation split…")
def r_catalog(p: Paths):
    from . import cases

    eng = r_demo_engine(p)
    probs = cases.saved_val_probs(p, eng)
    return probs, cases.build_catalog(eng, probs)


@st.cache_data(show_spinner=False)
def c_studies_meta(p: Paths):
    path = p.priv("data", "studies.parquet")
    if not path.is_file():
        return None
    import pandas as pd

    return pd.read_parquet(path, columns=["uid", "filenames", "projections"]).set_index("uid")


@st.cache_data(show_spinner=False, max_entries=1024)
def thumb_b64(path: str, size: int = 320) -> str:
    import base64
    import io

    from PIL import Image

    im = Image.open(path).convert("L")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=84)
    return base64.b64encode(buf.getvalue()).decode()


def gallery_card(p: Paths, it: dict, meta, img_h: int = 150) -> str:
    """A demo-case card: the study image if exported locally, else the case's real decision summary."""
    vs = [v for v in art.study_views(p, it["uid"], meta) if v[2] is not None]
    tone = {"rerouted": ("teal", "rejected → re-selected"), "abstained": ("warn", "rejected → abstained"), "accepted": ("ok", "accepted")}
    k, lab = tone[it["type"]]
    if vs:
        top = f'<div class="im" style="height:{img_h}px"><img src="data:image/jpeg;base64,{thumb_b64(str(vs[0][2]))}"></div>'
    else:
        naive = ", ".join(it["naive_unsupported"]) or "none"
        gate = {"rerouted": "rejects it and selects another report", "abstained": "rejects it and returns no report",
                "accepted": "accepts it"}[it["type"]]
        top = (f'<div class="sum"><div class="ln"><span class="k">Naive</span><span>top report · unsupported findings: <b>{esc(naive)}</b></span></div>'
               f'<div class="ln"><span class="k">Gate</span><span>{gate}</span></div>'
               f'<div class="ln"><span class="k">Search</span><span>{"extended · K = 5" if it["depth"] == 5 else "evaluated · K = 1"}</span></div></div>')
    return (f'<div class="rx-gal">{top}<div class="bd">{badge(lab, k)}<div class="tt" style="margin-top:.4rem">'
            f'Validation study {esc(it["uid"])}</div><div class="ds">{esc(it["title"])}</div></div></div>')


def engine_or_none(p: Paths):
    try:
        return r_demo_engine(p), None
    except art.ArtifactMissing as e:
        return None, f"missing {p.rel(e.path)}"
    except RuntimeError as e:
        return None, str(e)


@st.cache_data(show_spinner=False)
def c_report_sections(p: Paths) -> dict[str, tuple[str | None, str | None]]:
    """uid -> (findings, impression) from the private studies table; empty when it is absent."""
    path = p.priv("data", "studies.parquet")
    if not path.is_file():
        return {}
    import pandas as pd

    df = pd.read_parquet(path, columns=["uid", "findings", "impression"])
    clean = lambda x: None if x is None or (isinstance(x, float) and x != x) or not str(x).strip() else str(x)  # noqa: E731
    return {str(u): (clean(f), clean(i)) for u, f, i in zip_strict(df.uid, df.findings, df.impression)}
