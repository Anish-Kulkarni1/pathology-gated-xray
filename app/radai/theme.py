"""Light / dark theme for RAD-AI.

Light mode is the original clinical-research design and is left untouched. Dark mode is a
radiology-workstation palette (graphite panels, crisp text, teal accent). Every colour in the app's
CSS, inline HTML and Plotly figures is written once in light-theme hex; in dark mode those literals are
mapped through ``DARK`` at render time, so both themes share one set of components. Streamlit's own
widgets (buttons, selects, tabs, expanders, uploader, navigation) get explicit dark overrides in
``DARK_CSS``. Medical images are never recoloured: the viewer only sets the frame around them.
"""

from __future__ import annotations

import re

import streamlit as st

KEY = "rd_theme"
DEFAULT = "dark"

# Workstation palette
BG, NAV, PANEL, ELEV, BORDER = "#101820", "#151D26", "#1B2732", "#222F3B", "#30404D"
TEXT, TEXT_2, TEXT_3 = "#F1F5F9", "#A9B8C8", "#8798AA"
TEAL, GOOD, WARN, BAD = "#19A99A", "#35B99A", "#E5AC4A", "#E16F78"

# light-theme literal -> dark-theme value (lower-case keys)
DARK = {
    # surfaces
    "#fff": PANEL, "#ffffff": PANEL, "#ffffffee": NAV + "ee", "#f5f7fa": BG,
    "#fbfcfd": "#1E2A35", "#fafbfd": "#1E2A35", "#f6f8fa": "#1E2A35", "#f3f6f9": ELEV, "#f1f4f8": "#263441",
    "#eef2f6": "#2A3946", "#edf1f5": "#283744", "#f0f3f7": "#263441",
    # lines
    # chart series: the validated palette's own dark-surface steps
    "#257de0": "#338ced", "#f47230": "#e76624", "#00b894": "#00a888", "#f2a600": "#d28e05",
    "#ee7fac": "#e24d8b", "#008a17": "#0aac23", "#6a4ce2": "#9887ef", "#ec4647": "#eb6263",
    "#f7f9fb": "#1F2D39",
    "#e6eaf0": BORDER, "#e3e8ef": BORDER, "#e6edf7": BORDER, "#d5dde8": "#3A4B59", "#c9d3e0": "#46596B",
    "#c7d2df": "#46596B", "#b9c2ce": "#5A6D80",
    # inks
    "#0b1f3a": TEXT, "#1b2b44": "#E2E8F0", "#33445e": "#CBD5E1", "#42526b": "#C3CFDB", "#5b6b82": TEXT_2,
    "#71819a": TEXT_2, "#8a97ab": TEXT_3, "#9aa7b8": "#7E90A3", "#33415c": "#A3B3C6",
    # teal accent and tints
    "#0d7f7a": TEAL, "#0a6b67": "#3CC7B6", "#14a3a0": TEAL, "#0a6f86": "#137A8C", "#0891b2": "#38B2CF",
    "#e3f4f2": "#173D3B", "#e7f5f4": "#173D3B", "#e8f4f3": "#173D3B", "#f3fbfa": "#16302F", "#cdebe9": "#1D4D4A",
    "#bfe3df": "#1F5C56", "#9fd6d2": "#1F6F68", "#b9d9d7": "#2B5A56", "#5fb8b3": "#2E8F86", "#dfe5ec": "#2E3D4A",
    # status
    "#0f7b45": GOOD, "#ecf7f0": "#163327", "#cfe9d9": "#1F4D3A",
    "#9a6400": WARN, "#9a6408": WARN, "#d9a23a": WARN, "#fdf4e3": "#3A2F1A", "#fdf6e7": "#3A2F1A",
    "#fffaf0": "#2A2418", "#fffcf6": "#2A2418", "#f2e2bd": "#5A4A26", "#5b4a1f": "#E9C98A",
    "#b42318": BAD, "#7a271a": "#F3A3A9", "#fdecea": "#3D2026", "#fdeeec": "#3D2026", "#fdf6f5": "#33202A",
    "#fffbfb": "#2A1F25", "#f3d9d6": "#5A2E35", "#f6d3cf": "#5A2E35",
    "#f3f8ff": "#182838", "#c9dcf5": "#2B4A6B",
    # chart greys
    "#9aa5b5": "#8A9BAD", "#7b8798": "#9FB0C2",
    # image frame stays near-black
    "#0b0f14": "#0A1016",
}
_HEX = re.compile(r"#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")
_TEXT_WHITE = re.compile(r"(?<![\w-])(color|stroke|fill)\s*:\s*#fff(?:fff)?\b", re.I)


def mode() -> str:
    return st.session_state.get(KEY, DEFAULT)


def is_dark() -> bool:
    return mode() == "dark"


def remap(s: str) -> str:
    """Map light-theme colour literals to the active theme (identity in light mode)."""
    if not is_dark() or not s:
        return s
    s = _TEXT_WHITE.sub(lambda m: f"{m.group(1)}:#FFFFFE", s)  # white text on teal stays white
    return _HEX.sub(lambda m: DARK.get(m.group(0).lower(), m.group(0)), s)


def figure(fig):
    """Return the figure in the active theme (series colours and inks remapped, surfaces transparent)."""
    if not is_dark():
        return fig
    import plotly.graph_objects as go

    def walk(o):
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [walk(v) for v in o]
        if isinstance(o, str) and o.startswith("#"):
            return DARK.get(o.lower(), o)
        return o

    out = go.Figure(walk(fig.to_dict()))
    out.update_layout(hoverlabel=dict(bgcolor=ELEV, bordercolor=BORDER, font=dict(color=TEXT)))
    out.update_xaxes(automargin=True)
    out.update_yaxes(automargin=True)
    return out


def toggle() -> None:
    """Compact Light / Dark switch pinned to the top bar; the choice lives in session state."""
    st.session_state.setdefault(KEY, DEFAULT)

    def flip() -> None:
        v = st.session_state.get("rd_theme_seg")
        if v:
            st.session_state[KEY] = v

    st.session_state["rd_theme_seg"] = mode()
    with st.container(key="themebar"):
        st.segmented_control("Theme", ["light", "dark"], key="rd_theme_seg", on_change=flip, label_visibility="collapsed",
                             format_func=lambda x: {"light": ":material/light_mode: Light", "dark": ":material/dark_mode: Dark"}[x])


TOGGLE_CSS = """
<style>
[data-testid="stStatusWidget"]{position:fixed!important;top:3.85rem;right:1.1rem;z-index:1000003;background:#ffffff;border:1px solid #e6eaf0;border-radius:8px;padding:.15rem .5rem;box-shadow:0 4px 14px rgba(11,31,58,.08);}
.st-key-themebar{position:fixed;top:.62rem;right:3.6rem;z-index:1000002;width:auto!important;}
.st-key-themebar [data-testid="stButtonGroup"]{gap:0;}
.st-key-themebar button{min-height:0!important;padding:.18rem .6rem!important;font-size:.78rem!important;}
@media (max-width:767px){.st-key-themebar{top:.55rem;right:3.2rem;}}
</style>
"""

DARK_CSS = f"""
<style>
:root{{color-scheme:dark;}}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{{background:{BG}!important;color:{TEXT};}}
header[data-testid="stHeader"]{{background:{NAV}f2!important;border-bottom:1px solid {BORDER}!important;}}
header[data-testid="stHeader"] button,header[data-testid="stHeader"] svg{{color:{TEXT_2}!important;}}
[data-testid="stTopNavLink"],[data-testid="stTopNavLink"] p,[data-testid="stTopNavLink"] span{{color:{TEXT_2}!important;}}
[data-testid="stTopNavLink"]:hover{{background:{ELEV}!important;}}
[data-testid="stTopNavLink"][aria-current="page"],a[data-testid="stTopNavLink"][aria-current="page"]{{background:rgba(25,169,154,.14)!important;box-shadow:inset 0 -2px 0 {TEAL};}}
[data-testid="stTopNavLink"][aria-current="page"] p,[data-testid="stTopNavLink"][aria-current="page"] span{{color:{TEXT}!important;}}
section[data-testid="stSidebar"]{{background:{NAV}!important;border-right:1px solid {BORDER};}}
[data-testid="stSidebarNav"] a span{{color:{TEXT_2}!important;}}
[data-testid="stSidebarNav"] a[aria-current="page"]{{background:rgba(25,169,154,.14)!important;}}
[data-testid="stSidebarNav"] a[aria-current="page"] span{{color:{TEXT}!important;}}

h1,h2,h3,h4,h5,h6{{color:{TEXT}!important;}}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{{color:#C3CFDB;}}
[data-testid="stMarkdownContainer"] strong,[data-testid="stMarkdownContainer"] b{{color:{TEXT};}}
[data-testid="stMarkdownContainer"] code{{background:{ELEV};color:#D7E0EA;}}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{{color:{TEXT_3}!important;}}
[data-testid="stWidgetLabel"] p,label p{{color:{TEXT_2}!important;}}
[data-testid="stTooltipIcon"] svg{{color:{TEXT_3}!important;}}

/* buttons */
button[data-testid="stBaseButton-secondary"],button[data-testid="stBaseButton-tertiary"],[data-testid="stPopover"] button{{background:{ELEV}!important;border:1px solid {BORDER}!important;color:{TEXT}!important;}}
button[data-testid="stBaseButton-secondary"] *,[data-testid="stPopover"] button *{{color:{TEXT}!important;}}
button[data-testid="stBaseButton-secondary"]:hover,[data-testid="stPopover"] button:hover{{border-color:{TEAL}!important;background:#273746!important;}}
button[data-testid="stBaseButton-secondary"]:disabled{{opacity:.55;}}
button[data-testid="stBaseButton-primary"]{{background:{TEAL}!important;border-color:{TEAL}!important;}}
button[data-testid="stBaseButton-primary"]:hover{{background:#15938A!important;}}
button[data-testid="stBaseButton-primary"]:disabled{{background:#2B5A56!important;border-color:#2B5A56!important;}}
/* segmented controls */
[data-testid="stButtonGroup"] button{{background:{PANEL}!important;border-color:{BORDER}!important;color:{TEXT_2}!important;}}
[data-testid="stButtonGroup"] button *{{color:inherit!important;}}
[data-testid="stButtonGroup"] button[aria-checked="true"],[data-testid="stButtonGroup"] button[kind*="Active"]{{background:rgba(25,169,154,.18)!important;border-color:{TEAL}!important;color:{TEXT}!important;}}

/* inputs, selects, menus */
[data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="input"]>div,input,textarea{{background:{PANEL}!important;border-color:{BORDER}!important;color:{TEXT}!important;}}
[data-baseweb="select"] *{{color:{TEXT}!important;}}
[data-baseweb="select"] svg{{fill:{TEXT_2}!important;}}
[data-baseweb="popover"]>div,[data-baseweb="menu"],ul[role="listbox"]{{background:{ELEV}!important;border-color:{BORDER}!important;}}
ul[role="listbox"] li,[data-baseweb="menu"] li{{color:{TEXT}!important;background:transparent;}}
ul[role="listbox"] li:hover,ul[role="listbox"] li[aria-selected="true"],[data-baseweb="menu"] li:hover{{background:#2A3946!important;}}
[data-testid="stPopoverBody"]{{background:{PANEL}!important;border:1px solid {BORDER}!important;}}
[data-baseweb="tooltip"]>div,[data-baseweb="tooltip"] div{{background:{ELEV}!important;color:{TEXT}!important;}}

/* tabs, expanders, status */
.stTabs [data-baseweb="tab-list"]{{border-bottom-color:{BORDER}!important;}}
.stTabs [data-baseweb="tab"]{{color:{TEXT_2}!important;background:transparent!important;}}
.stTabs [data-baseweb="tab"] p{{color:inherit!important;}}
.stTabs [aria-selected="true"],.stTabs [aria-selected="true"] p{{color:{TEXT}!important;}}
.stTabs [data-baseweb="tab-highlight"]{{background:{TEAL}!important;}}
.stTabs [data-baseweb="tab-border"]{{background:{BORDER}!important;}}
[data-testid="stExpander"] details{{background:{PANEL}!important;border-color:{BORDER}!important;}}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{{color:{TEXT}!important;}}
[data-testid="stExpander"] summary{{background:transparent!important;}}
[data-testid="stExpander"] details[open]>summary{{background:{PANEL}!important;border-bottom:1px solid {BORDER};}}
[data-testid="stExpander"] summary:hover{{background:{ELEV}!important;}}
[data-testid="stExpanderDetails"]{{background:{PANEL};}}
[data-testid="stStatusWidget"]{{background:{ELEV}!important;border-color:{BORDER}!important;}}

/* uploader */
[data-testid="stFileUploaderDropzone"]{{background:{PANEL}!important;border-color:#3A4B59!important;}}
[data-testid="stFileUploaderDropzone"]:hover{{background:#1E2F38!important;border-color:{TEAL}!important;}}
[data-testid="stFileUploaderDropzone"] *{{color:{TEXT_2};}}
[data-testid="stFileUploaderDropzone"]::before{{color:{TEXT}!important;}}
[data-testid="stFileUploaderFile"] *{{color:{TEXT_2}!important;}}

/* code, misc */
[data-testid="stCode"] pre,pre{{background:#0F1720!important;color:#D7E0EA!important;}}
hr{{border-color:{BORDER}!important;}}
[data-testid="stLogo"]{{filter:none;}}
::-webkit-scrollbar{{width:10px;height:10px;}} ::-webkit-scrollbar-thumb{{background:#2E3D4A;border-radius:8px;}}
::-webkit-scrollbar-track{{background:{BG};}}
</style>
"""
