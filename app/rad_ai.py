"""RAD-AI — AI-assisted chest X-ray report retrieval (research prototype).

Run from the repository root:

    streamlit run app/rad_ai.py

Upload → Analysis (frozen BiomedCLIP + saved classifier) → Results (naive vs pathology-gated retrieval)
→ Report (the selected historical report and why). Performance and About read saved files only.
The app never trains, tunes or re-runs the test evaluation.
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

from radai import components as ui_c, theme  # noqa: E402

st.set_page_config(page_title="RAD-AI · Chest X-ray Report Retrieval", page_icon=":material/radiology:",
                   layout="wide", initial_sidebar_state="collapsed")
st.session_state.setdefault(theme.KEY, theme.DEFAULT)
ui_c.inject()
theme.toggle()

V = APP_DIR / "views"
nav = st.navigation([
    st.Page(V / "analysis.py", title="Analysis", icon=":material/upload_file:", default=True),
    st.Page(V / "results.py", title="Results", icon=":material/monitoring:"),
    st.Page(V / "report.py", title="Report", icon=":material/description:"),
    st.Page(V / "performance.py", title="Performance", icon=":material/insights:"),
    st.Page(V / "about.py", title="About", icon=":material/info:"),
], position="top")
st.logo(str(APP_DIR / "static" / ("logo_dark.svg" if theme.is_dark() else "logo.svg")), size="large")
nav.run()
