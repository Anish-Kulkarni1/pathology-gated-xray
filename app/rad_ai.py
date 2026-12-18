"""RAD-AI — research dashboard for the pathology-gated chest X-ray retrieval experiment.

Run from the repository root:

    streamlit run app/rad_ai.py

The app is read-only with respect to the experiment: it never trains, tunes or re-runs the test
evaluation. See app/radai/paths.py for where artifacts are read from.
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
from radai import ui  # noqa: E402
from radai.paths import get_paths  # noqa: E402

st.set_page_config(page_title="RAD-AI · Pathology-gated CXR retrieval", page_icon=":material/radiology:",
                   layout="wide", initial_sidebar_state="expanded")
ui.inject_css()

V = APP_DIR / "views"
pages = [
    st.Page(V / "dashboard.py", title="Research Dashboard", icon=":material/monitoring:", default=True),
    st.Page(V / "analysis.py", title="X-ray Analysis", icon=":material/radiology:"),
    st.Page(V / "retrieval.py", title="Retrieval Demonstration", icon=":material/manage_search:"),
    st.Page(V / "stress.py", title="Stress Testing", icon=":material/stacked_line_chart:"),
    st.Page(V / "methodology.py", title="Methodology", icon=":material/science:"),
]

st.logo(str(APP_DIR / "static" / "logo.svg"), size="large")

nav = st.navigation(pages, position="sidebar")

with st.sidebar:
    paths = get_paths()
    try:
        rr = art.run_record(paths)
        sha, ok = art.frozen_sha_matches(paths)
        run = rr["runs"][-1] if isinstance(rr.get("runs"), list) and rr["runs"] else rr
        st.markdown(
            f'<div class="rad-disclaimer"><b>Run</b> <code>{ui.esc(paths.run)}</code><br>'
            f'Test evaluated once: {ui.esc(str(run.get("timestamp", run.get("time", "")))[:19])}<br>'
            f'Frozen config <code>{sha[:12]}…</code> {ui.badge("hash OK" if ok else "hash mismatch", "ok" if ok else "bad")}</div>',
            unsafe_allow_html=True)
    except (art.ArtifactMissing, KeyError):
        st.caption("Run record not found.")
    st.markdown(f'<div class="rad-disclaimer">⚕︎ {ui.DISCLAIMER}</div>', unsafe_allow_html=True)

nav.run()
