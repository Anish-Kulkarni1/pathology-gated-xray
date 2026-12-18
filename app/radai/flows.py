"""Navigation and actions shared by several pages (open a demo case, go to results)."""

from __future__ import annotations

import streamlit as st

from . import artifacts as art, cases, ui
from .paths import Paths

PAGE = {
    "home": "views/home.py",
    "analysis": "views/analysis.py",
    "recent": "views/recent.py",
    "results": "views/results.py",
    "performance": "views/performance.py",
    "about": "views/about.py",
}


def demo_views(p: Paths, uid: str) -> list[cases.View]:
    meta = ui.c_studies_meta(p)
    return [cases.View(name=fn, projection=proj, path=str(path) if path else None)
            for fn, proj, path in art.study_views(p, uid, meta)]


def open_demo(p: Paths, item: dict | None = None) -> bool:
    """Open a genuine precomputed validation case; with no item, cycle through the featured ones."""
    eng, err = ui.engine_or_none(p)
    if eng is None:
        st.session_state["rx_flash"] = f"Demo cases need the private experiment cache ({err})."
        return False
    probs, cat = ui.r_catalog(p)
    if not cat:
        st.session_state["rx_flash"] = "No demonstration cases could be built from the validation split."
        return False
    if item is None:
        i = st.session_state.get("rx_demo_i", 0)
        item = cat[i % len(cat)]
        st.session_state["rx_demo_i"] = i + 1
    cases.open_case(cases.demo_case(eng, probs, item, demo_views(p, item["uid"])))
    return True


def go(page: str) -> None:
    st.switch_page(PAGE[page])
