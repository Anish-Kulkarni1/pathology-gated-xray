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
        "historical radiology reports, and uses a pathology gate to reject reports that contradict the image."
        if not ss.ax_views else "Frozen BiomedCLIP encoder · saved per-finding classifiers · pathology-gated report retrieval",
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

# --- study loaded: workstation ---------------------------------------------------------------------------------
from src.data.schema import LABELS  # noqa: E402

fzc = ui.c_frozen(P)
fz, active = fzc["conditions"]["C2"]["params"], set(fzc["active_labels"])
cur = cases.current()
case = cur if (ss.get("ax_case_id") and cur is not None and cur.id == ss.ax_case_id) else None


def changed() -> None:
    ss.pop("ax_case_id", None)
    ss.pop("ax_viewer_seg", None)


left, right = st.columns([1.5, 1], gap="medium")
with left:
    with st.container(key="ws_viewer"):
        C.viewer([{"data": v["data"], "projection": v["projection"], "name": v["name"],
                   "info": f"{v['w']}×{v['h']} · {v['format']}"} for v in ss.ax_views], key="ax_viewer")

    with st.container(key="ws_study"):
        hd = st.columns([1, 1], vertical_alignment="center")
        hd[0].markdown(ui.theme.remap(f'<div class="rd-tbar"><div class="t">{ui.icon("layers", 16)}Study</div></div>'),
                       unsafe_allow_html=True)
        hd[1].markdown(ui.theme.remap(f'<div class="rd-tbar" style="justify-content:flex-end"><span class="m">{len(ss.ax_views)} of '
                                      f'{service.MAX_VIEWS} views · set the projection of each</span></div>'), unsafe_allow_html=True)
        for i, v in enumerate(ss.ax_views):
            row = st.columns([2.6, 1.4, .45], vertical_alignment="center", gap="small")
            row[0].markdown(f"**{v['name']}**  \n<span class='rd-muted'>{v['w']}×{v['h']} · {v['format']}</span>", unsafe_allow_html=True)
            proj = row[1].selectbox("Projection", ["Frontal", "Lateral"], index=0 if v["projection"] == "Frontal" else 1,
                                    key=f"ax_proj_{v['sha']}", label_visibility="collapsed")
            if proj != v["projection"]:
                v["projection"] = proj
                ss.pop("ax_case_id", None)
                st.rerun()
            if row[2].button("", key=f"ax_rm_{v['sha']}", icon=":material/close:", help="Remove this view", use_container_width=True):
                ss.ax_views.pop(i)
                changed()
                st.rerun()
        if len(ss.ax_views) < service.MAX_VIEWS:
            more = st.file_uploader("Add another view", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                                    key=f"ax_more_{ss.ax_up}", label_visibility="collapsed")
            if more:
                add(more)
                ss.pop("ax_viewer_seg", None)
                st.rerun()
        for e in ss.ax_errors:
            ui.note(ui.esc(e), warn=True)

        b = st.columns([1.7, 1])
        go_btn = b[0].button("Analyse X-ray", type="primary", icon=":material/play_arrow:", use_container_width=True,
                             disabled=not live)
        if b[1].button("Clear study", icon=":material/restart_alt:", use_container_width=True):
            reset()
            ss.pop("ax_viewer_seg", None)
            st.rerun()
        stat = (f'<span><b>Analysed</b> in {case.meta["total_s"]:.1f}s · {case.meta.get("device", "cpu")}</span>' if case
                else "<span>Not analysed yet</span>")
        ui.html_(f'<div class="rd-statusbar"><span><i class="dot{"" if enc.ok else " off"}"></i>Frozen BiomedCLIP ViT-B/16 · '
                 f'{"ready" if enc.ok else "unavailable"}</span><span><i class="dot{"" if chk.ok else " off"}"></i>Classifier '
                 f'{"verified against the frozen build" if chk.ok else "not verified"}</span>{stat}</div>')

        if go_btn and live:
            with st.status("Analysing study…", expanded=True) as s:
                st.write(f"Encoding {len(ss.ax_views)} view(s) with frozen BiomedCLIP (first run downloads ~800 MB)…")
                try:
                    new_case = service.analyse(P, clf, ss.ax_views, neighbours(P))
                except inference.EncoderError as e:
                    s.update(label="The encoder failed", state="error")
                    st.code(str(e))
                    st.stop()
                new_case.title = f"Uploaded study · {time.strftime('%H:%M')}"
                st.write("Scored the findings with the verified classifier.")
                eng, err = ui.engine_or_none(P)
                if eng is not None:
                    st.write("Retrieving historical reports and applying the pathology gate…")
                    cases.run(eng, new_case)
                cases.open_case(new_case)
                ss.ax_case_id = new_case.id
                s.update(label=f"Analysis complete in {new_case.meta['total_s']:.1f}s", state="complete")
            st.rerun()

with right:
    with st.container(key="ws_path"):
        badge = (C.pill(f"Analysed · {case.meta['encode_s']:.1f}s", "ok") if case else C.pill("Awaiting analysis", "neutral"))
        ui.html_(f'<div class="rd-pathhead"><div><div class="t">Pathology Analysis</div><div class="s">Image-predicted '
                 f'probabilities for 14 findings · not diagnoses</div></div><div>{badge}</div></div>')
        if case is None:
            ui.html_('<div class="rd-wait">' + "".join(f'<div class="r"><span>{ui.esc(lab)}</span><div class="t"></div></div>'
                                                      for lab in LABELS) + "</div>")
            ui.html_(f'<div class="rd-gate">Click <b>Analyse X-ray</b> to encode the study with the frozen BiomedCLIP model and '
                     f"score each finding with its saved classifier. The pathology gate then checks retrieved reports against "
                     f"the {len(active)} gate-active findings.</div>")
        else:
            if case.meta.get("in_range") is False:
                ui.note(f"<b>Unusual image.</b> Less similar to every library study than 99% of validation studies "
                        f"(cosine {case.meta['nearest']:.3f} vs {case.meta['q01']:.3f}). Predictions may be unreliable.", warn=True)
            probs = {lab: float(case.probs[i]) for i, lab in enumerate(LABELS)}
            C.predictions(service.signals(probs, active, fz["tau_pos"], fz["tau_abn"]), fz["tau_pos"], fz["tau_abn"])
            ui.html_(f'<div class="rd-gate"><b>Pathology gate.</b> Uses the {len(active)} findings with validation AUROC ≥ 0.65. '
                     f"A retrieved report is rejected if it states a finding below {fz['tau_pos']}, or describes a normal study "
                     f"while a gate finding exceeds {fz['tau_abn']}.</div>")
            st.write("")
            if st.button("Open retrieval results", type="primary", icon=":material/arrow_forward:", use_container_width=True):
                flows.go("results")
