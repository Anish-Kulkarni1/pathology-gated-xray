"""Home — product entry point: start an analysis, open a demo case, see readiness and performance."""

from __future__ import annotations

import streamlit as st

from radai import artifacts as art, cases, flows, inference, ui
from radai.paths import get_paths

P = get_paths()
ui.topbar("Home", cases.current())

enc = inference.check_encoder(P)
try:
    _, chk = ui.r_classifier(P)
except art.ArtifactMissing as e:
    chk = inference.ClassifierCheck(False, notes=[str(e)])
eng, eng_err = ui.engine_or_none(P)
catalog = ui.r_catalog(P)[1] if eng is not None else []
meta = ui.c_studies_meta(P)
n_img = sum(1 for it in catalog for v in art.study_views(P, it["uid"], meta) if v[2] is not None)

if msg := st.session_state.pop("rx_flash", None):
    ui.note(msg, warn=True)

left, right = st.columns([1.55, 1], gap="medium")
with left:
    ui.html_(
        '<div class="rx-hero"><div class="mark">' + ui.icon("scan", 26) + '</div>'
        '<div class="nm">RAD-AI</div><div class="tg">Intelligent Chest X-ray Report Retrieval</div>'
        '<div class="ds">Analyse a chest X-ray study, retrieve the most similar historical radiology report, and let a '
        'pathology gate reject reports that contradict what the image shows — or abstain when none fit.</div></div>')
    b = st.columns([1, 1, 1.2])
    if b[0].button("Start new analysis", type="primary", icon=":material/add_photo_alternate:", use_container_width=True):
        flows.go("analysis")
    if b[1].button("Load demo case", icon=":material/play_circle:", use_container_width=True, disabled=not catalog,
                   help=None if catalog else "Demo cases need the private experiment cache"):
        if flows.open_demo(P):
            flows.go("results")
with right, ui.card("ready"):
    ui.section("System readiness", "Checked against the saved artifacts", "shield")
    ok, warn = ("ok", "check"), ("warn", "alert")
    ui.html_(ui.status_list([
        ("brain", "BiomedCLIP image encoder", "frozen · 512-d", ui.badge("ready", *ok) if enc.ok else ui.badge("unavailable", *warn)),
        ("gauge", "Pathology classifier", "hash-pinned to the frozen build", ui.badge("verified", *ok) if chk.ok else ui.badge("unavailable", *warn)),
        ("database", "Report library", f"{eng.audit['library_size']:,} historical reports · FAISS" if eng else "private cache required",
         ui.badge("online", *ok) if eng else ui.badge("offline", *warn)),
        ("play", "Demo cases", f"{len(catalog)} genuine validation studies" + (f" · {n_img} images local" if catalog else ""),
         ui.badge("available", *ok) if catalog else ui.badge("unavailable", *warn)),
    ]))
    if eng is None:
        st.caption(f"Retrieval and demos are offline: {eng_err}.")

# --- demo cases -------------------------------------------------------------------------------------------
if catalog:
    st.write("")
    ui.h1("Demonstration cases", "Real validation studies from the experiment · precomputed predictions · retrieval runs live")
    show = []
    for t in ("rerouted", "abstained", "accepted"):
        show += [it for it in catalog if it["type"] == t][:1]
    show += [it for it in catalog if it not in show][: 4 - len(show)]
    cols = st.columns(len(show), gap="medium")
    for col, it in zip(cols, show, strict=True):
        with col:
            ui.html_(ui.gallery_card(P, it, meta))
            if st.button("Open case", key=f"home_demo_{it['uid']}", use_container_width=True, icon=":material/arrow_forward:"):
                if flows.open_demo(P, it):
                    flows.go("results")
    if n_img == 0:
        st.caption("Study images stay in the private dataset copy and are not bundled with the app; export them with scripts/export_demo_images.py to show them here.")

# --- performance at a glance ------------------------------------------------------------------------------
m = None
try:
    m = ui.c_metrics(P)
except art.ArtifactMissing:
    pass
if m:
    st.write("")
    C, D = m["conditions"], m["paired_differences"]["C2-C1"]
    with ui.card("perf"):
        a, b = st.columns([3, 1], vertical_alignment="center")
        with a:
            ui.section("Performance at a glance", f"Held-out test set · {m['n_test']} studies · 95% bootstrap CIs", "chart")
        with b:
            if st.button("View performance", icon=":material/insights:", use_container_width=True, type="tertiary"):
                flows.go("performance")
        c = st.columns(3)
        u = D["halluc_U_study_rate_ans"]
        with c[0]:
            ui.html_(ui.kv([("Unsupported findings · naive → gated",
                             f"{C['C1']['halluc_U_study_rate_ans']['value']:.3f} → {C['C2']['halluc_U_study_rate_ans']['value']:.3f}"),
                            ("Paired difference", ui.delta(u["diff"], True, (u["ci_low"], u["ci_high"])))]))
        with c[1]:
            f = D["micro_f1_14_ans"]
            ui.html_(ui.kv([("Clinical micro-F1 · naive → gated",
                             f"{C['C1']['micro_f1_14_ans']['value']:.3f} → {C['C2']['micro_f1_14_ans']['value']:.3f}"),
                            ("Paired difference", ui.delta(f["diff"], False, (f["ci_low"], f["ci_high"])))]))
        with c[2]:
            ui.html_(ui.kv([("Coverage · gated", f"{C['C2']['coverage']['value']:.1%}"),
                            ("Abstains on", f"{C['C2']['abstention_rate']['value']:.1%} of studies")]))

# --- this session ------------------------------------------------------------------------------------------
hist = cases.history()
if hist:
    st.write("")
    with ui.card("hist"):
        a, b = st.columns([3, 1], vertical_alignment="center")
        with a:
            ui.section("Recent cases", "This session", "file")
        with b:
            if st.button("All cases", type="tertiary", use_container_width=True, icon=":material/history:"):
                flows.go("recent")
        for c in hist[:3]:
            x = st.columns([3, 1.4, 1], vertical_alignment="center")
            x[0].markdown(f"**{c.title}** · {c.created}")
            x[1].html(ui.badge("live inference", "teal") if c.kind == "live" else ui.badge("precomputed demo", "neutral"))
            if x[2].button("Open", key=f"home_hist_{c.id}", use_container_width=True):
                cases.open_case(c)
                flows.go("results")
