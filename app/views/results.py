"""Results — the analysed image, its 14 pathology signals, and naive vs pathology-gated retrieval."""

from __future__ import annotations

import streamlit as st

from radai import cases, components as C, flows, service, ui
from radai.paths import get_paths

P = get_paths()
case = cases.current()

if case is None:
    C.title("Results", "Analyse an X-ray first. Results for the current study stay here while you move between pages.")
    ui.empty_state("No study analysed yet", "Upload a chest X-ray on the Analysis page, or open a sample study.", ic="scan")
    if st.button("Go to Analysis", type="primary", icon=":material/upload_file:"):
        flows.go("analysis")
    st.stop()

eng, err = ui.engine_or_none(P)
fz = ui.c_frozen(P)["conditions"]["C2"]["params"]
active = set(ui.c_frozen(P)["active_labels"])

kind = "Live analysis" if case.kind == "live" else "Sample study · saved predictions"
C.title(case.title.replace("Validation study", "Sample study"),
        f"{kind} · {' + '.join(v.projection for v in case.views) or 'study'}"
        + (f" · encoded in {case.meta['encode_s']:.1f}s" if case.kind == "live" else ""), kicker="Results")

if case.meta.get("in_range") is False:
    ui.note(f"<b>Unusual image.</b> This study is less similar to every library study than 99% of validation studies "
            f"(cosine {case.meta['nearest']:.3f} vs {case.meta['q01']:.3f}). Predictions and retrieval may be unreliable.", warn=True)

# --- image + predictions ------------------------------------------------------------------------------------
left, right = st.columns([1.1, 1], gap="medium")
with left, st.container(key="ws_rviewer"):
    C.viewer([{"data": v.data, "path": v.path, "projection": v.projection,
               "name": v.name if case.kind == "live" else f"IU X-RAY · STUDY {case.val_uid}",
               "info": "LIVE ANALYSIS" if case.kind == "live" else "SAMPLE STUDY · SAVED PREDICTIONS"}
              for v in case.views], key=f"img_{case.id}", height="min(56vh,540px)")
with right, st.container(key="ws_rpath"):
    from src.data.schema import LABELS

    probs = {lab: float(case.probs[i]) for i, lab in enumerate(LABELS)}
    ui.html_('<div class="rd-pathhead"><div><div class="t">Pathology Analysis</div><div class="s">Probabilities from logistic '
             "regressions on the frozen image embedding · not diagnoses</div></div></div>")
    C.predictions(service.signals(probs, active, fz["tau_pos"], fz["tau_abn"]), fz["tau_pos"], fz["tau_abn"])

ui.html_('<div class="rd-rule"></div>')

# --- retrieval comparison -------------------------------------------------------------------------------------
if eng is None:
    ui.empty_state("Report library offline", f"Retrieval needs the private experiment cache ({ui.esc(err)}).", ic="database", bad=True)
    st.stop()

h = st.columns([2.2, 1], vertical_alignment="bottom")
with h[0]:
    C.h2("Report retrieval", f"Most similar historical studies from a library of {eng.audit['library_size']:,} training reports")
with h[1]:
    depth = st.segmented_control("Candidates checked", list(cases.DEPTHS), default=case.depth if case.depth in cases.DEPTHS else 1,
                                 format_func={1: "Top 1 (evaluated)", 5: "Top 5"}.get, key=f"depth_{case.id}") or case.depth
    case.depth = depth
res = cases.run(eng, case, depth)
d = service.decide(res, active)

C.verdict(d)
a, b = st.columns(2, gap="medium")
with a:
    C.retrieval_card("Naive retrieval", d.naive, "naive", res.outcome.get("C1") if res.reference else None)
with b:
    C.retrieval_card("Pathology-gated", d.gated, "gated", res.outcome.get("C2") if res.reference and d.gated else None)

if depth != 1:
    grid = ui.c_val_grid(P)
    v = grid[(grid.strategy == "C2") & (grid.tau_pos == fz["tau_pos"]) & (grid.tau_abn == fz["tau_abn"]) & (grid.k == depth)]
    if len(v):
        st.caption(f"Checking the top {depth} is not the configuration evaluated on the test set. On validation it answered "
                   f"{v.coverage.iloc[0]:.1%} of studies with an unsupported-finding rate of {v.halluc_U_study_rate_ans.iloc[0]:.3f}.")
if res.reference:
    st.caption("“vs radiologist” compares the report's findings with this sample study's own radiologist report "
               "(labels from the rule-based labeler).")

st.write("")
c = st.columns([1, 1, 2.2])
if c[0].button("Open report", type="primary", icon=":material/description:", use_container_width=True):
    flows.go("report")
if c[1].button("New analysis", icon=":material/add:", use_container_width=True):
    flows.go("analysis")
