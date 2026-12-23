"""Presentation components for the RAD-AI product pages (navigation chrome, upload, image, predictions,
retrieval comparison, report viewer). Pure rendering: all values come from ``service`` objects."""

from __future__ import annotations

import base64
import io

import streamlit as st

from . import theme, ui
from .service import Assessment, Decision, Signal
from src.utils.compat import zip_strict

CSS = """
<style>
@media (min-width:768px){section[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stExpandSidebarButton"]{display:none!important;}}
.block-container{max-width:1320px;padding-top:3.9rem!important;padding-bottom:4rem!important;}
header[data-testid="stHeader"]{background:#ffffffee;border-bottom:1px solid #e6eaf0;backdrop-filter:saturate(1.4) blur(8px);}
[data-testid="stTopNavLink"] p,[data-testid="stNavLink"] span{font-weight:550;}

.rd-title{display:flex;justify-content:space-between;align-items:flex-end;gap:1rem;flex-wrap:wrap;margin:.6rem 0 1.4rem 0;}
.rd-title h1{font-family:Manrope,Inter,sans-serif;font-weight:800;font-size:2rem;letter-spacing:-.03em;color:#0b1f3a;margin:0;padding:0;line-height:1.15;}
.rd-title p{color:#5b6b82;font-size:1rem;margin:.35rem 0 0 0;max-width:640px;line-height:1.5;}
.rd-kicker{font-size:.72rem;letter-spacing:.1em;text-transform:uppercase;font-weight:700;color:#0d7f7a;margin-bottom:.35rem;}
.rd-h2{font-family:Manrope,Inter,sans-serif;font-weight:750;font-size:1.08rem;color:#0b1f3a;margin:0 0 .15rem 0;letter-spacing:-.01em;}
.rd-sub{color:#71819a;font-size:.84rem;margin:0 0 .9rem 0;}
.rd-rule{height:1px;background:#e6eaf0;margin:1.6rem 0;}
.rd-muted{color:#71819a;font-size:.82rem;line-height:1.5;}

/* upload */
[data-testid="stFileUploaderDropzone"]{border:1.5px dashed #c7d2df!important;border-radius:14px!important;background:#fff!important;padding:2rem 1.4rem!important;transition:all .15s;min-height:210px;display:flex!important;flex-direction:column-reverse;justify-content:center;align-items:center;gap:.9rem;text-align:center;}
[data-testid="stFileUploaderDropzone"]::before{content:"Drag and drop chest X-ray images";font-family:Manrope,Inter,sans-serif;font-weight:750;font-size:1.05rem;color:#0b1f3a;order:3;}
[class*="st-key-ax_more"] [data-testid="stFileUploaderDropzone"]{min-height:0!important;padding:.55rem .9rem!important;flex-direction:row!important;justify-content:space-between!important;gap:.6rem;}
[class*="st-key-ax_more"] [data-testid="stFileUploaderDropzone"]::before{content:"Add another view";font-size:.86rem;font-weight:650;order:0;}
[class*="st-key-ax_more"] [data-testid="stFileUploaderDropzoneInstructions"]{display:none!important;}
[data-testid="stFileUploaderDropzone"]:hover{border-color:#0d7f7a!important;background:#f3fbfa!important;}
.rd-steps{display:flex;gap:1.6rem;flex-wrap:wrap;margin-top:1.1rem;}
.rd-steps div{display:flex;align-items:center;gap:.5rem;color:#42526b;font-size:.85rem;}
.rd-steps b{width:22px;height:22px;border-radius:999px;background:#e8f4f3;color:#0d7f7a;display:grid;place-items:center;font-size:.72rem;}

/* image */
.rd-img{border-radius:12px;overflow:hidden;background:#0b0f14;border:1px solid #e6eaf0;}
.rd-img img{width:100%;display:block;}
.rd-imgcap{display:flex;justify-content:space-between;color:#71819a;font-size:.78rem;margin:.45rem .1rem 0 .1rem;}
.rd-noimg{border:1px dashed #d5dde8;border-radius:12px;padding:2rem 1rem;text-align:center;color:#71819a;font-size:.82rem;background:#fbfcfd;}

/* predictions */
.rd-pred{display:grid;grid-template-columns:minmax(130px,1.15fr) minmax(70px,1.5fr) 42px 94px;gap:.7rem;align-items:center;padding:.42rem 0;border-bottom:1px solid #f0f3f7;font-size:.86rem;}
.rd-pred:last-child{border-bottom:0;}
.rd-pred .n{color:#0b1f3a;font-weight:550;line-height:1.25;}
.rd-pred .n small{display:block;color:#9aa7b8;font-weight:450;font-size:.72rem;}
.rd-pred .t{position:relative;height:8px;border-radius:999px;background:#eef2f6;}
.rd-pred .f{position:absolute;left:0;top:0;bottom:0;border-radius:999px;}
.rd-pred .k{position:absolute;top:-4px;bottom:-4px;width:1.5px;background:#9aa7b8;opacity:.6;}
.rd-pred .v{font-variant-numeric:tabular-nums;font-weight:650;color:#0b1f3a;text-align:right;}
.rd-pill{display:inline-flex;align-items:center;justify-content:center;padding:.12rem .5rem;border-radius:999px;font-size:.72rem;font-weight:650;white-space:nowrap;}
.rd-pill.likely{background:#e3f4f2;color:#0a6b67;}
.rd-pill.uncertain{background:#fdf4e3;color:#9a6408;}
.rd-pill.unlikely{background:#f1f4f8;color:#5b6b82;}
.rd-pill.dim{background:#f6f8fa;color:#8a97ab;border:1px solid #e6eaf0;}
.rd-pill.not_assessed{background:#fff;color:#9aa7b8;border:1px dashed #d5dde8;}
.rd-pill.ok{background:#e3f4f2;color:#0a6b67;} .rd-pill.bad{background:#fdecea;color:#b42318;} .rd-pill.abs{background:#fdf4e3;color:#9a6408;}
.rd-pill.neutral{background:#f1f4f8;color:#42526b;}
.rd-legend{display:flex;gap:1rem;flex-wrap:wrap;margin-top:.8rem;font-size:.76rem;color:#71819a;align-items:center;}

/* retrieval */
.rd-verdict{display:flex;gap:.9rem;align-items:flex-start;border-radius:12px;padding:1rem 1.15rem;margin-bottom:1rem;border:1px solid;}
.rd-verdict.accepted{background:#f3fbfa;border-color:#bfe3df;} .rd-verdict.reselected{background:#f3f8ff;border-color:#c9dcf5;}
.rd-verdict.abstained{background:#fffaf0;border-color:#f2e2bd;}
.rd-verdict .ic{width:34px;height:34px;border-radius:10px;display:grid;place-items:center;flex:none;background:#fff;border:1px solid #e6eaf0;color:#0b1f3a;}
.rd-verdict .h{font-family:Manrope,Inter,sans-serif;font-weight:800;font-size:1.05rem;color:#0b1f3a;}
.rd-verdict .s{color:#42526b;font-size:.88rem;margin-top:.15rem;line-height:1.5;}
.rd-cmp{border:1px solid #e6eaf0;border-radius:12px;background:#fff;padding:1rem 1.1rem;height:100%;}
.rd-cmp.rej{border-color:#f3d9d6;} .rd-cmp.sel{border-color:#9fd6d2;box-shadow:0 0 0 3px #e3f4f2;} .rd-cmp.abs{border-color:#f2e2bd;background:#fffcf6;}
.rd-cmp .top{display:flex;justify-content:space-between;align-items:center;margin-bottom:.7rem;}
.rd-cmp .lab{font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;font-weight:700;color:#71819a;}
.rd-cmp .id{font-family:Manrope,Inter,sans-serif;font-weight:750;font-size:1.02rem;color:#0b1f3a;}
.rd-cmp .meta{color:#71819a;font-size:.8rem;margin:.1rem 0 .7rem 0;}
.rd-row{display:grid;grid-template-columns:150px 1fr;gap:.6rem;padding:.38rem 0;border-top:1px solid #f0f3f7;font-size:.82rem;align-items:start;}
.rd-row .k{color:#71819a;}
.rd-tag{display:inline-block;margin:0 .25rem .25rem 0;padding:.08rem .45rem;border-radius:6px;font-size:.76rem;font-weight:550;}
.rd-tag.ok{background:#e3f4f2;color:#0a6b67;} .rd-tag.bad{background:#fdecea;color:#b42318;} .rd-tag.dim{background:#f1f4f8;color:#5b6b82;}
.rd-none{color:#9aa7b8;font-size:.8rem;}
.rd-why{margin-top:.65rem;padding:.6rem .7rem;border-radius:8px;background:#fdf6f5;color:#7a271a;font-size:.8rem;line-height:1.45;}

/* report viewer */
.rd-doc{background:#fff;border:1px solid #e6eaf0;border-radius:14px;box-shadow:0 1px 2px rgba(11,31,58,.04),0 8px 24px rgba(11,31,58,.04);overflow:hidden;}
.rd-doc .hd{padding:1.2rem 1.5rem;border-bottom:1px solid #eef2f6;display:flex;justify-content:space-between;gap:1rem;flex-wrap:wrap;background:#fbfcfd;}
.rd-doc .hd .t{font-family:Manrope,Inter,sans-serif;font-weight:800;font-size:1.15rem;color:#0b1f3a;}
.rd-doc .hd .m{color:#71819a;font-size:.8rem;margin-top:.2rem;}
.rd-doc .bd{padding:1.4rem 1.5rem 1.6rem 1.5rem;}
.rd-doc .sec{font-size:.72rem;letter-spacing:.12em;text-transform:uppercase;font-weight:750;color:#0d7f7a;margin:0 0 .45rem 0;}
.rd-doc .txt{font-family:'Source Serif 4',Georgia,serif;font-size:1.02rem;line-height:1.7;color:#1b2b44;margin:0 0 1.3rem 0;white-space:pre-wrap;}
.rd-doc .ft{padding:.8rem 1.5rem;border-top:1px solid #eef2f6;color:#8a97ab;font-size:.76rem;background:#fbfcfd;}
.rd-abs{text-align:center;padding:2.6rem 1.5rem;}
.rd-abs .ic{width:52px;height:52px;border-radius:14px;margin:0 auto .9rem auto;display:grid;place-items:center;background:#fdf4e3;color:#9a6408;}
.rd-abs .t{font-family:Manrope,Inter,sans-serif;font-weight:800;font-size:1.25rem;color:#0b1f3a;}
.rd-abs .s{color:#5b6b82;font-size:.92rem;max-width:520px;margin:.4rem auto 0 auto;line-height:1.55;}
.rd-facts{display:grid;grid-template-columns:repeat(3,1fr);gap:.8rem;margin-bottom:1rem;}
.rd-fact{border:1px solid #e6eaf0;border-radius:12px;background:#fff;padding:.75rem .9rem;}
.rd-fact .k{font-size:.72rem;color:#71819a;font-weight:600;letter-spacing:.02em;}
.rd-fact .v{font-family:Manrope,Inter,sans-serif;font-weight:800;font-size:1.05rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;color:#0b1f3a;margin-top:.15rem;}
.rd-explain{border:1px solid #e6eaf0;border-radius:14px;background:#fff;padding:1.1rem 1.2rem;}
.rd-explain ul{margin:.3rem 0 0 0;padding-left:1.1rem;} .rd-explain li{margin:.35rem 0;color:#33445e;font-size:.88rem;line-height:1.5;}
.rd-foot{position:fixed;left:0;right:0;bottom:0;z-index:50;padding:.45rem 1.5rem;background:#ffffffee;border-top:1px solid #e6eaf0;color:#8a97ab;font-size:.72rem;display:flex;justify-content:space-between;gap:1rem;backdrop-filter:blur(6px);}
.rd-foot span:last-child{white-space:nowrap;}
@media (max-width:900px){.rd-foot span:last-child{display:none;}}
@media (max-width:900px){.rd-facts{grid-template-columns:1fr;}.rd-pred{grid-template-columns:120px 1fr 44px;}.rd-pred .s{display:none;}}

/* workstation */
div[class*="st-key-ws_"]{background:#fff;border:1px solid #e6eaf0;border-radius:12px;padding:.8rem .95rem .9rem .95rem;box-shadow:0 1px 2px rgba(11,31,58,.04);}
div[class*="st-key-ws_"] div[class*="st-key-ws_"]{border:0;box-shadow:none;padding:0;background:transparent;}
.rd-tbar{display:flex;align-items:center;justify-content:space-between;gap:.6rem;}
.rd-tbar .t{font-family:Manrope,Inter,sans-serif;font-weight:750;font-size:.95rem;color:#0b1f3a;display:flex;gap:.45rem;align-items:center;}
.rd-tbar .t svg{color:#0d7f7a;}
.rd-tbar .m{font-size:.74rem;color:#71819a;}
.rd-viewer{background:#0b0f14;border-radius:10px;overflow:hidden;border:1px solid #1d2733;margin-top:.55rem;display:flex;flex-direction:column;}
.rd-viewer .strip{display:flex;justify-content:space-between;align-items:center;gap:.8rem;padding:.42rem .7rem;background:#0e151c;font:600 .68rem/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;color:#9fb0c2;letter-spacing:.05em;}
.rd-viewer .strip.top{border-bottom:1px solid #1d2733;} .rd-viewer .strip.bot{border-top:1px solid #1d2733;}
.rd-viewer .strip span:last-child{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.rd-viewer .stage{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;padding:.4rem;}
.rd-viewer .stage img{max-width:100%;max-height:100%;object-fit:contain;display:block;}
.rd-viewer .pj{display:inline-block;padding:.12rem .5rem;border-radius:4px;background:rgba(25,169,154,.9);color:#fff;font-weight:700;letter-spacing:.08em;}
.rd-viewer.empty{align-items:center;justify-content:center;}
.rd-viewer .ph{color:#8798aa;font-size:.82rem;text-align:center;line-height:1.6;}
.rd-viewer .ph code{background:#1b2732;color:#c9d4df;padding:.05rem .3rem;border-radius:4px;}
.rd-statusbar{display:flex;flex-wrap:wrap;gap:.35rem 1.1rem;align-items:center;font-size:.76rem;color:#71819a;margin-top:.7rem;padding-top:.6rem;border-top:1px solid #f0f3f7;}
.rd-statusbar b{color:#0b1f3a;font-weight:650;}
.rd-statusbar .dot{width:7px;height:7px;border-radius:999px;display:inline-block;margin-right:.35rem;background:#0f7b45;}
.rd-statusbar .dot.off{background:#b42318;}
.rd-pathhead{display:flex;justify-content:space-between;align-items:flex-start;gap:.6rem;margin-bottom:.35rem;}
.rd-pathhead .t{font-family:Manrope,Inter,sans-serif;font-weight:800;font-size:1.12rem;color:#0b1f3a;letter-spacing:-.01em;}
.rd-pathhead .s{font-size:.76rem;color:#71819a;margin-top:.1rem;}
.rd-gate{margin-top:.75rem;padding:.6rem .75rem;border-radius:8px;background:#f3fbfa;border:1px solid #cdebe9;font-size:.78rem;color:#42526b;line-height:1.5;}
.rd-gate b{color:#0b1f3a;}
.rd-wait{padding:.15rem 0;}
.rd-wait .r{display:grid;grid-template-columns:1fr 70px;gap:.6rem;align-items:center;padding:.38rem 0;border-bottom:1px solid #f0f3f7;font-size:.84rem;color:#71819a;}
.rd-wait .r .t{height:8px;border-radius:999px;background:#eef2f6;}
.rd-rej{border:1px solid #f3d9d6;border-left:3px solid #b42318;border-radius:10px;background:#fffbfb;padding:.75rem .9rem;margin:.2rem 0 .7rem 0;}
.rd-rej .h{display:flex;justify-content:space-between;gap:.6rem;font-size:.86rem;color:#0b1f3a;font-weight:700;}
.rd-rej .h span{font-weight:500;color:#71819a;font-size:.78rem;}
.rd-rej .txt{font-family:'Source Serif 4',Georgia,serif;font-size:.9rem;line-height:1.6;color:#33445e;margin-top:.5rem;}

/* tables */
.rx-tablewrap{overflow-x:auto;border:1px solid #e6eaf0;border-radius:10px;background:#fff;margin:.3rem 0 .7rem 0;}
.rx-table{width:100%;border-collapse:collapse;font-size:.8rem;margin:0;border:0;}
.rx-table th,.rx-table td{border-left:0!important;border-right:0!important;border-top:0!important;}
.rx-table th{background:#f3f6f9;color:#42526b;font-weight:650;text-align:left;padding:.5rem .65rem;border-bottom:1px solid #e6eaf0;white-space:nowrap;}
.rx-table td{padding:.45rem .65rem;border-bottom:1px solid #f0f3f7;color:#33445e;vertical-align:top;line-height:1.4;}
.rx-table tr:last-child td{border-bottom:0;}
.rx-table tbody tr:hover td{background:#fbfcfd;}
.rx-table .n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}
.rx-tablewrap.wide td{white-space:nowrap;}
</style>

"""

LEVEL = {"likely": "Likely", "uncertain": "Uncertain", "unlikely": "Unlikely", "not_assessed": "Not assessed"}
BAR = {"likely": "#0d7f7a", "uncertain": "#d9a23a", "unlikely": "#b9c2ce", "not_assessed": "#eef2f6"}


def inject() -> None:
    ui.inject_css()
    st.html(theme.remap(CSS) + theme.TOGGLE_CSS + (theme.DARK_CSS if theme.is_dark() else ""))
    footer()


def title(heading: str, sub: str = "", kicker: str = "") -> None:
    k = f'<div class="rd-kicker">{ui.esc(kicker)}</div>' if kicker else ""
    ui.html_(f'<div class="rd-title"><div>{k}<h1>{ui.esc(heading)}</h1>' + (f"<p>{sub}</p>" if sub else "") + "</div></div>")


def h2(text: str, sub: str = "") -> None:
    ui.html_(f'<div class="rd-h2">{ui.esc(text)}</div>' + (f'<div class="rd-sub">{sub}</div>' if sub else '<div style="height:.6rem"></div>'))


def footer() -> None:
    ui.html_(f'<div class="rd-foot"><span>{ui.DISCLAIMER}</span><span>RAD-AI · IU X-Ray · frozen research build</span></div>')


def pill(text: str, kind: str) -> str:
    return f'<span class="rd-pill {kind}">{ui.esc(text)}</span>'


# --- image ------------------------------------------------------------------------------------------------
def _b64(data: bytes, size: int = 1100) -> str:
    from PIL import Image

    im = Image.open(io.BytesIO(data)).convert("L")
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def image(data: bytes | None = None, path: str | None = None, caption_left: str = "", caption_right: str = "") -> None:
    if data is None and path:
        with open(path, "rb") as f:
            data = f.read()
    if data is None:
        ui.html_('<div class="rd-noimg">' + ui.icon("image", 22) + "<br>Study image not available locally.<br>"
                 "Sample studies show images once exported with <code>scripts/export_demo_images.py</code>.</div>")
        return
    ui.html_(f'<div class="rd-img"><img src="data:image/jpeg;base64,{_b64(data)}" alt="Chest X-ray"></div>'
             f'<div class="rd-imgcap"><span>{ui.esc(caption_left)}</span><span>{ui.esc(caption_right)}</span></div>')


def viewer(items: list[dict], key: str, height: str = "min(58vh,580px)", label: str = "Image viewer") -> None:
    """PACS-style viewer: one image on a dark frame with corner metadata and a view switcher.

    ``items``: dicts with data|path, projection, name, info. The image is shown as stored (grayscale, no filters)."""
    avail = [it for it in items if it.get("data") is not None or it.get("path")]
    seg_key = f"{key}_seg"
    if len(avail) > 1:
        st.session_state.setdefault(seg_key, 0)
        if st.session_state[seg_key] is None or st.session_state[seg_key] >= len(avail):
            st.session_state[seg_key] = 0
    sel = st.session_state.get(seg_key, 0) if len(avail) > 1 else 0
    top = st.columns([1, 1.3], vertical_alignment="center")
    top[0].markdown(theme.remap(f'<div class="rd-tbar"><div class="t">{ui.icon("scan", 16)}{ui.esc(label)}</div></div>'),
                    unsafe_allow_html=True)
    if len(avail) > 1:
        with top[1]:
            st.segmented_control("View", list(range(len(avail))), key=seg_key, label_visibility="collapsed",
                                 format_func=lambda i: f"{avail[i]['projection']} · {i + 1}")
    elif items:
        top[1].markdown(theme.remap(f'<div class="rd-tbar" style="justify-content:flex-end"><span class="m">'
                                    f'{len(items)} view{"s" if len(items) != 1 else ""}</span></div>'), unsafe_allow_html=True)
    if not avail:
        names = " + ".join(it["projection"] for it in items) or "—"
        ui.html_(f'<div class="rd-viewer empty" style="height:{height}"><div class="ph">{ui.icon("image", 26)}<br>'
                 f"Study image not available locally ({ui.esc(names)}).<br>Sample studies show images once exported with "
                 "<code>scripts/export_demo_images.py</code>.</div></div>")
        return
    it = avail[sel]
    data = it.get("data")
    if data is None:
        with open(it["path"], "rb") as f:
            data = f.read()
    ui.html_(f'<div class="rd-viewer" style="height:{height}"><div class="strip top"><span class="pj">{ui.esc(it["projection"].upper())}'
             f'</span><span>{ui.esc(it.get("name") or "")}</span></div><div class="stage"><img src="data:image/jpeg;base64,'
             f'{_b64(data, 1400)}" alt="Chest X-ray, {ui.esc(it["projection"])} view"></div><div class="strip bot">'
             f'<span>{ui.esc(it.get("info") or "")}</span><span>VIEW {sel + 1}/{len(avail)}</span></div></div>')


def case_images(case) -> None:
    views = [v for v in case.views if v.data is not None or v.path]
    if not views:
        image()
        names = " + ".join(v.projection for v in case.views)
        if names:
            ui.html_(f'<div class="rd-imgcap"><span>{ui.esc(names)}</span><span>image kept private</span></div>')
        return
    key = f"img_sel_{case.id}"
    sel = st.session_state.get(key, 0) if len(views) > 1 else 0
    sel = min(sel, len(views) - 1)
    v = views[sel]
    image(v.data, v.path, v.projection, v.name if case.kind == "live" else "")
    if len(views) > 1:
        cols = st.columns(len(views))
        for i, (c, vv) in enumerate(zip_strict(cols, views)):
            if c.button(vv.projection, key=f"{key}_{i}", use_container_width=True, type="primary" if i == sel else "secondary"):
                st.session_state[key] = i
                st.rerun()


# --- predictions ------------------------------------------------------------------------------------------
def predictions(sig: list[Signal], tau_pos: float, tau_abn: float) -> None:
    rows = []
    for s in sig:
        if s.p is None:
            bar, val = "", "—"
        else:
            colour = BAR[s.level] if s.gate else "#d5dde8"
            bar = (f'<div class="f" style="width:{100 * s.p:.1f}%;background:{colour}"></div>'
                   f'<div class="k" style="left:{100 * tau_pos:.1f}%"></div><div class="k" style="left:{100 * tau_abn:.1f}%"></div>')
            val = f"{s.p:.2f}"
        note = "no classifier" if s.p is None else ("" if s.gate else "not used by gate")
        rows.append(f'<div class="rd-pred"><div class="n">{ui.esc(s.label)}' + (f"<small>{note}</small>" if note else "") +
                    f'</div><div class="t">{bar}</div><div class="v">{val}</div><div class="s">'
                    f'{pill(LEVEL[s.level], s.level if (s.gate or s.p is None) else "dim")}</div></div>')
    ui.html_("".join(rows))
    ui.html_(f'<div class="rd-legend">{pill("Likely", "likely")} p &gt; {tau_abn} {pill("Uncertain", "uncertain")} '
             f'{tau_pos}–{tau_abn} {pill("Unlikely", "unlikely")} p &lt; {tau_pos} <span>· tick marks show the gate thresholds · grey rows are not used by the gate (validation AUROC &lt; 0.65 or not a pathology)</span></div>')


# --- retrieval --------------------------------------------------------------------------------------------
_VERDICT_ICON = {"accepted": "check", "reselected": "split", "abstained": "ban"}


def verdict(d: Decision) -> None:
    ui.html_(f'<div class="rd-verdict {d.verdict}"><div class="ic">{ui.icon(_VERDICT_ICON[d.verdict], 18)}</div>'
             f'<div><div class="h">{ui.esc(d.headline)}</div><div class="s">{ui.esc(d.summary)}</div></div></div>')


def _tags(items, kind: str) -> str:
    if not items:
        return '<span class="rd-none">none</span>'
    return "".join(f'<span class="rd-tag {kind}">{ui.esc(x if isinstance(x, str) else f"{x[0]} · {x[1]:.2f}")}</span>' for x in items)


def retrieval_card(label: str, a: Assessment | None, kind: str, reference: dict | None = None) -> None:
    """kind: naive | gated. ``a`` None = the gate abstained."""
    if a is None:
        ui.html_(f'<div class="rd-cmp abs"><div class="top"><span class="lab">{label}</span>{pill("Abstained", "abs")}</div>'
                 '<div class="id">No report returned</div><div class="meta">Every candidate was rejected by the gate.</div>'
                 '<div class="rd-row"><span class="k">Why</span><span>Returning any of them would assert findings the image '
                 "does not support.</span></div></div>")
        return
    c = a.candidate
    if kind == "naive":
        st_pill = pill("Rejected by gate", "bad") if c.rejected else pill("Passes gate", "ok")
        cls = "rej" if c.rejected else ""
    else:
        st_pill, cls = pill("Selected", "ok"), "sel"
    rows = [("Pathology agreement", _tags(a.agree, "ok")), ("Contradictions", _tags(a.contradict, "bad"))]
    if a.normal:
        rows.insert(0, ("Report type", "normal study" + (' · <span class="rd-tag bad">contradicted</span>' if c.rule2 else "")))
    if a.unchecked:
        rows.append(("Not checkable", _tags(a.unchecked, "dim")))
    if reference is not None:
        o = reference
        u = o.get("unsupported", [])
        rows.append(("vs radiologist", (_tags(u, "bad") + " unsupported") if u else '<span class="rd-tag ok">no unsupported findings</span>'))
    body = "".join(f'<div class="rd-row"><span class="k">{k}</span><span>{v}</span></div>' for k, v in rows)
    why = (f'<div class="rd-why">Rejected: it {"; ".join(ui.esc(r) for r in a.reasons)}.</div>' if c.rejected and kind == "naive" else "")
    ui.html_(f'<div class="rd-cmp {cls}"><div class="top"><span class="lab">{label}</span>{st_pill}</div>'
             f'<div class="id">Report #{ui.esc(c.uid)}</div><div class="meta">Rank {c.rank} · similarity {c.sim:.3f}</div>{body}{why}</div>')


# --- report viewer ------------------------------------------------------------------------------------------
def report_document(uid: str, findings: str | None, impression: str | None, meta: str) -> None:
    def sec(name: str, text: str | None) -> str:
        t = ui.esc(text.strip()) if text and str(text).strip() and str(text) != "nan" else '<span class="rd-none">Not reported in the source.</span>'
        return f'<div class="sec">{name}</div><div class="txt">{t}</div>'

    ui.html_(f'<div class="rd-doc"><div class="hd"><div><div class="t">Chest X-ray report</div><div class="m">{meta}</div></div>'
             f'<div>{pill("Retrieved · historical report #" + uid, "neutral")}</div></div>'
             f'<div class="bd">{sec("Findings", findings)}{sec("Impression", impression)}</div>'
             '<div class="ft">Retrieved verbatim from the IU X-Ray training library. RAD-AI does not write or edit report text. '
             "&quot;XXXX&quot; marks de-identified text in the source dataset.</div></div>")


def abstention_document(n: int) -> None:
    ui.html_(f'<div class="rd-doc"><div class="rd-abs"><div class="ic">{ui.icon("ban", 24)}</div>'
             '<div class="t">No report selected</div>'
             f'<div class="s">{"The retrieved report" if n == 1 else f"All {n} retrieved reports"} contradicted the image\'s pathology profile, so RAD-AI abstained. '
             "Abstaining is a deliberate safety outcome: no historical report is presented as describing this study.</div></div></div>")


def facts(items: list[tuple[str, str]]) -> None:
    ui.html_('<div class="rd-facts">' + "".join(f'<div class="rd-fact"><div class="k">{ui.esc(k)}</div><div class="v">{v}</div></div>'
                                                for k, v in items) + "</div>")


def rejected_card(rank: int, uid: str, sim: float, reasons: list[str], text: str | None) -> None:
    t = f'<div class="txt">{ui.esc(text)}</div>' if text else ""
    ui.html_(f'<div class="rd-rej"><div class="h">Rank {rank} · report #{ui.esc(uid)}<span>similarity {sim:.3f} · '
             f'{pill("Rejected by gate", "bad")}</span></div><div class="rd-why" style="margin-top:.5rem">Rejected: it '
             f'{"; ".join(ui.esc(r) for r in reasons)}.</div>{t}</div>')
