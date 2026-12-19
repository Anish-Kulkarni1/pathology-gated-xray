"""Analysis — the home screen: upload a chest X-ray study and analyse it with the frozen pipeline."""

from __future__ import annotations

import time

import numpy as np
import streamlit as st

from radai import artifacts as art, cases, components as C, flows, inference, service, ui
from radai.paths import get_paths

P = get_paths()
ss = st.session_state
ss.setdefault("ax_views", [])
ss.setdefault("ax_up", 0)
ss.setdefault("ax_errors", [])
ss.setdefault("ax_sel", 0)


@st.cache_resource(show_spinner=False)
def neighbours(p):
    stt = art.private_status(p)
    if not stt.has("train_image_emb"):
        return None
    return np.load(stt.present["train_image_emb"]), (np.load(stt.present["val_image_emb"]) if stt.has("val_image_emb") else None)


enc = inference.check_encoder(P)
try:
    clf, chk = ui.r_classifier(P)
except art.ArtifactMissing as e:
    clf, chk = None, inference.ClassifierCheck(False, notes=[str(e)])
live = enc.ok and chk.ok


def add(files) -> None:
    errs = []
    for f in files:
        try:
            ss.ax_views.append(service.validate_image(f.name, f.getvalue(), ss.ax_views))
        except service.ImageRejected as e:
            errs.append(str(e))
    ss.ax_errors = errs
    ss.ax_up += 1
    ss.pop("ax_case_id", None)


def reset() -> None:
    ss.ax_views, ss.ax_errors, ss.ax_sel = [], [], 0
    ss.pop("ax_case_id", None)
    ss.ax_up += 1


C.title("Chest X-ray Analysis",
        "Upload a chest X-ray. RAD-AI scores 14 findings with a frozen BiomedCLIP model, retrieves the most similar "
        "historical radiology reports, and uses a pathology gate to reject reports that contradict the image.",
        kicker="RAD-AI · Report retrieval")

if msg := ss.pop("rx_flash", None):
    ui.note(ui.esc(msg), warn=True)
if not live:
    ui.note("<b>Live analysis is unavailable on this machine.</b> " + ui.esc("; ".join(enc.notes + chk.notes)) +
            " Sample studies still work from the saved experiment outputs.", warn=True)

# --- empty state: large drop zone ----------------------------------------------------------------------------
if not ss.ax_views:
    up = st.file_uploader("Drop a chest X-ray here, or browse", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                          key=f"ax_drop_{ss.ax_up}", help="PNG or JPEG · frontal and/or lateral views of one examination (up to 4)")
    if up:
        add(up)
        st.rerun()
    for e in ss.ax_errors:
        ui.note(ui.esc(e), warn=True)
    ui.html_('<div class="rd-steps"><div><b>1</b>Upload frontal and/or lateral views</div><div><b>2</b>Analyse with the frozen model</div>'
             '<div><b>3</b>Review findings, retrieval and the selected report</div></div>')

    eng, _ = ui.engine_or_none(P)
    if eng is not None:
        probs, catalog = ui.r_catalog(P)
        st.write("")
        with st.popover("No X-ray at hand? Open a sample study", icon=":material/folder_open:"):
            st.caption("Real validation studies from the experiment, with predictions saved by the pipeline. "
                       "Retrieval and the gate run live.")
            labels = {f"{it['uid']}|{it['type']}": f"Study {it['uid']} · {cases.DEMO_TYPES[it['type']][0]}" for it in catalog}
            pick = st.selectbox("Sample study", list(labels), format_func=labels.get, label_visibility="collapsed")
            if st.button("Open sample", type="primary", use_container_width=True):
                item = next(it for it in catalog if f"{it['uid']}|{it['type']}" == pick)
                if flows.open_demo(P, item):
                    flows.go("results")
    st.stop()

# --- study loaded ----------------------------------------------------------------------------------------------
left, right = st.columns([1.15, 1], gap="large")
with left:
    sel = min(ss.ax_sel, len(ss.ax_views) - 1)
    v = ss.ax_views[sel]
    C.image(v["data"], caption_left=f"{v['projection']} view", caption_right=f"{v['name']} · {v['w']}×{v['h']}")

with right:
    C.h2("Study", f"{len(ss.ax_views)} of {service.MAX_VIEWS} views · set the projection of each")
    for i, v in enumerate(ss.ax_views):
        row = st.columns([2.4, 1.5, .55, .55], vertical_alignment="center", gap="small")
        row[0].markdown(f"**{v['name']}**  \n<span class='rd-muted'>{v['w']}×{v['h']} · {v['format']}</span>", unsafe_allow_html=True)
        proj = row[1].selectbox("Projection", ["Frontal", "Lateral"], index=0 if v["projection"] == "Frontal" else 1,
                                key=f"ax_proj_{v['sha']}", label_visibility="collapsed")
        if proj != v["projection"]:
            v["projection"] = proj
            ss.pop("ax_case_id", None)
            st.rerun()
        if row[2].button("", key=f"ax_view_{v['sha']}", icon=":material/visibility:", help="Preview",
                         type="primary" if i == sel else "secondary", use_container_width=True):
            ss.ax_sel = i
            st.rerun()
        if row[3].button("", key=f"ax_rm_{v['sha']}", icon=":material/close:", help="Remove", use_container_width=True):
            ss.ax_views.pop(i)
            ss.ax_sel = 0
            ss.pop("ax_case_id", None)
            st.rerun()
    if len(ss.ax_views) < service.MAX_VIEWS:
        more = st.file_uploader("Add another view", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                                key=f"ax_more_{ss.ax_up}", label_visibility="collapsed")
        if more:
            add(more)
            st.rerun()
    for e in ss.ax_errors:
        ui.note(ui.esc(e), warn=True)

    st.write("")
    done = ss.get("ax_case_id") and cases.current() is not None and cases.current().id == ss.ax_case_id
    b = st.columns([1.6, 1])
    go_btn = b[0].button("Analyse X-ray", type="primary", icon=":material/play_arrow:", use_container_width=True, disabled=not live)
    if b[1].button("Clear", icon=":material/restart_alt:", use_container_width=True):
        reset()
        st.rerun()
    if done:
        if st.button("View results", icon=":material/arrow_forward:", use_container_width=True):
            flows.go("results")
    ui.html_(f'<div class="rd-muted" style="margin-top:.8rem">{ui.icon("cpu", 13)} Frozen BiomedCLIP ViT-B/16 · '
             f'{"ready" if enc.ok else "unavailable"} &nbsp;·&nbsp; {ui.icon("shield", 13)} classifier '
             f'{"verified against the frozen build" if chk.ok else "not verified"}</div>')

    if go_btn and live:
        with st.status("Analysing study…", expanded=True) as s:
            st.write(f"Encoding {len(ss.ax_views)} view(s) with frozen BiomedCLIP (first run downloads ~800 MB)…")
            try:
                case = service.analyse(P, clf, ss.ax_views, neighbours(P))
            except inference.EncoderError as e:
                s.update(label="The encoder failed", state="error")
                st.code(str(e))
                st.stop()
            case.title = f"Uploaded study · {time.strftime('%H:%M')}"
            st.write("Scored 14 findings with the verified classifier.")
            eng, err = ui.engine_or_none(P)
            if eng is not None:
                st.write("Retrieving historical reports and applying the pathology gate…")
                cases.run(eng, case)
            cases.open_case(case)
            ss.ax_case_id = case.id
            s.update(label=f"Analysis complete in {case.meta['total_s']:.1f}s", state="complete")
        flows.go("results")
