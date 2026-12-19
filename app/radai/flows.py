"""Navigation and shared actions (open a sample study, move between pages)."""

from __future__ import annotations

import streamlit as st

from . import artifacts as art, cases, ui
from .paths import Paths

PAGE = {
    "analysis": "views/analysis.py",
    "results": "views/results.py",
    "report": "views/report.py",
    "performance": "views/performance.py",
    "about": "views/about.py",
}


def demo_views(p: Paths, uid: str) -> list[cases.View]:
    meta = ui.c_studies_meta(p)
    return [cases.View(name=fn, projection=proj, path=str(path) if path else None)
            for fn, proj, path in art.study_views(p, uid, meta)]


def open_demo(p: Paths, item: dict) -> bool:
    """Open a genuine validation study with its saved predictions (labelled as a sample, not live)."""
    eng, err = ui.engine_or_none(p)
    if eng is None:
        st.session_state["rx_flash"] = f"Sample studies need the private experiment cache ({err})."
        return False
    probs, _ = ui.r_catalog(p)
    cases.open_case(cases.demo_case(eng, probs, item, demo_views(p, item["uid"])))
    return True


def go(page: str) -> None:
    st.switch_page(PAGE[page])
