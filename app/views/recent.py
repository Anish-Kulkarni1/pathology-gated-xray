"""Recent Cases — cases opened this session, and the library of genuine demonstration cases."""

from __future__ import annotations

import streamlit as st

from radai import cases, flows, ui
from radai.paths import get_paths

P = get_paths()
ui.topbar("Recent Cases", cases.current())
ui.h1("Cases", "Studies analysed in this session and real demonstration cases from the validation split.")

eng, err = ui.engine_or_none(P)
hist = cases.history()

with ui.card("session"):
    ui.section("This session", "Cases are kept in memory only; uploads are never written to disk", "file")
    if not hist:
        c = st.columns([2.2, 1, 1], vertical_alignment="center")
        c[0].caption("No cases opened yet in this session.")
        if c[1].button("New analysis", icon=":material/add_photo_alternate:", use_container_width=True):
            flows.go("analysis")
        if c[2].button("Load demo case", icon=":material/play_circle:", use_container_width=True, disabled=eng is None):
            if flows.open_demo(P):
                flows.go("results")
    else:
        hd = st.columns([2.2, 1.4, .9, 1.9, 1], vertical_alignment="center")
        for x, t in zip(hd, ["Case", "Source", "Opened", "Gated decision (evaluated K = 1)", ""], strict=True):
            x.caption(t)
        for c in hist:
            row = st.columns([2.2, 1.4, .9, 1.9, 1], vertical_alignment="center")
            row[0].markdown(f"**{c.title}** · {len(c.views)} view(s)")
            row[1].html(ui.badge("live inference", "teal", "zap") if c.kind == "live" else ui.badge("precomputed demo", "neutral", "database"))
            row[2].markdown(c.created)
            if eng is not None:
                r = cases.run(eng, c, 1)
                row[3].html(ui.badge("abstained", "warn", "ban") if r.chosen["C2"] < 0 else ui.badge("report accepted", "ok", "check"))
            if row[4].button("Open", key=f"rc_open_{c.id}", use_container_width=True, icon=":material/arrow_forward:"):
                cases.open_case(c)
                flows.go("results")

st.write("")
if eng is None:
    with ui.card("demo_off"):
        ui.empty_state("Demonstration library unavailable", f"It is built from the private experiment cache ({ui.esc(err)}).", ic="database", bad=True)
    st.stop()

probs, catalog = ui.r_catalog(P)
meta = ui.c_studies_meta(P)
with ui.card("demo"):
    ui.section("Demonstration library", f"{len(catalog)} genuine validation studies · predictions saved by the pipeline · "
               "selected automatically to show each gate behaviour", "database")
    tone = {"rerouted": "teal", "abstained": "warn", "accepted": "ok"}
    for t, (title, blurb) in cases.DEMO_TYPES.items():
        items = [it for it in catalog if it["type"] == t]
        if not items:
            continue
        ui.html_(f'<div style="margin:.6rem 0 .5rem 0">{ui.badge(title, tone[t])} <span class="rx-src">{ui.esc(blurb)}</span></div>')
        cols = st.columns(4, gap="small")
        for col, it in zip(cols, items, strict=False):
            with col:
                ui.html_(ui.gallery_card(P, it, meta, 120))
                if st.button("Open", key=f"lib_{t}_{it['uid']}", use_container_width=True):
                    if flows.open_demo(P, it):
                        flows.go("results")
