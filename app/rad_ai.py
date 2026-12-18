"""RAD-AI — Intelligent Chest X-ray Report Retrieval.

Run from the repository root:

    streamlit run app/rad_ai.py

The app never trains, tunes or re-runs the test evaluation. It runs the frozen encoder and the saved
classifier on uploads, runs the pipeline's retrieval and gating code, and reads saved results.
See app/radai/paths.py for where artifacts are read from.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
REPO = APP_DIR.parent
for p in (str(REPO), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

from radai import artifacts as art  # noqa: E402
from radai import cases, ui  # noqa: E402
from radai.paths import get_paths  # noqa: E402

st.set_page_config(page_title="RAD-AI · Intelligent Chest X-ray Report Retrieval", page_icon=":material/radiology:",
                   layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

V = APP_DIR / "views"
nav = st.navigation({
    "Workspace": [
        st.Page(V / "home.py", title="Home", icon=":material/home:", default=True),
        st.Page(V / "analysis.py", title="New Analysis", icon=":material/add_photo_alternate:"),
        st.Page(V / "recent.py", title="Recent Cases", icon=":material/history:"),
        st.Page(V / "results.py", title="Retrieval Results", icon=":material/fact_check:"),
    ],
    "Insights": [
        st.Page(V / "performance.py", title="Performance", icon=":material/insights:"),
        st.Page(V / "about.py", title="About", icon=":material/info:"),
    ],
}, position="sidebar")

st.logo(str(APP_DIR / "static" / "logo.svg"), size="large")

with st.sidebar:
    paths = get_paths()
    case = cases.current()
    if case is not None:
        kind = "Live inference" if case.kind == "live" else "Precomputed demo"
        ui.html_(f'<div class="rx-side"><div class="t">Open case</div><div class="r"><b>{ui.esc(case.title)}</b></div>'
                 f'<div class="r">{kind} · {len(case.views)} view(s)</div></div>')
    try:
        sha, ok = art.frozen_sha_matches(paths)
        ui.html_('<div class="rx-side"><div class="t">System</div>'
                 f'<div class="r">Model config <span>{ui.badge("verified" if ok else "mismatch", "ok" if ok else "bad", "check" if ok else "x")}</span></div>'
                 f'<div class="r">Build <code>{sha[:10]}</code></div></div>')
    except art.ArtifactMissing:
        pass
    ui.html_(f'<div class="rx-legal">{ui.DISCLAIMER}</div>')

nav.run()
