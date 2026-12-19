"""Report — the historical report RAD-AI selected for the current study, and why."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from radai import cases, components as C, flows, service, ui
from radai.paths import get_paths

P = get_paths()
case = cases.current()

if case is None:
    C.title("Report", "The selected historical report for the current study appears here after analysis.")
    ui.empty_state("No study analysed yet", "Upload a chest X-ray on the Analysis page, or open a sample study.", ic="file")
    if st.button("Go to Analysis", type="primary", icon=":material/upload_file:"):
        flows.go("analysis")
    st.stop()

eng, err = ui.engine_or_none(P)
if eng is None:
    C.title("Report")
    ui.empty_state("Report library offline", f"Needs the private experiment cache ({ui.esc(err)}).", ic="database", bad=True)
    st.stop()

fz = ui.c_frozen(P)
active = set(fz["active_labels"])
res = cases.run(eng, case)
d = service.decide(res, active)
sections = ui.c_report_sections(P)
depth_note = "top 1 candidate (evaluated configuration)" if case.depth == 1 else f"top {case.depth} candidates"

status = {"accepted": ("Accepted by pathology gate", "ok"), "reselected": ("Selected by pathology gate", "ok"),
          "abstained": ("Abstained", "abs")}[d.verdict]
C.title("Retrieved report", f"{ui.esc(case.title.replace('Validation study', 'Sample study'))} · "
        f"{C.pill(*status)}", kicker="Report")

main, side = st.columns([1.65, 1], gap="large")
with main:
    if d.gated is None:
        C.abstention_document(len(res.candidates))
    else:
        g = d.gated
        C.facts([("Source report", f"#{ui.esc(g.candidate.uid)}"), ("Retrieval similarity", f"{g.candidate.sim:.3f}"),
                 ("Pathology agreement", "Normal · consistent" if g.normal and not g.agree
                  else f"{len(g.agree)} supported · {len(g.contradict)} conflicts")])
        f, i = sections.get(g.candidate.uid, (None, None))
        if f is None and i is None and g.candidate.report_text:
            f = g.candidate.report_text
        C.report_document(g.candidate.uid, f, i, f"Rank {g.candidate.rank} of {len(res.candidates)} · {depth_note}")

with side:
    why: list[str] = []
    if d.gated is not None:
        g = d.gated
        if g.agree:
            why.append("Findings supported by the image: <b>" + ", ".join(f"{ui.esc(x)} ({p:.2f})" for x, p in g.agree) + "</b>.")
        if g.normal and not g.agree:
            why.append("It describes a normal study, and no checkable pathology reaches the "
                       f"{res.settings.tau_abn} confidence that would contradict that.")
        why.append("Contradictions with the image: <b>none</b> — every checkable finding it states has probability ≥ "
                   f"{res.settings.tau_pos}.")
        if g.unchecked:
            why.append("Not checkable (no validated classifier): " + ui.esc(", ".join(g.unchecked)) + ".")
        if d.verdict == "accepted":
            why.append("It is also the most similar report, so naive retrieval and the gate agree.")
    for a in d.rejected:
        why.append(f"Rank {a.candidate.rank} (#{ui.esc(a.candidate.uid)}) was rejected: it " + "; ".join(ui.esc(r) for r in a.reasons) + ".")
    if d.gated is None:
        why.append("With no compatible candidate, the system returns nothing rather than a contradicted report.")
    ui.html_('<div class="rd-explain"><div class="rd-h2">Why this ' + ("outcome" if d.gated is None else "report") +
             "?</div><ul>" + "".join(f"<li>{w}</li>" for w in why) + "</ul></div>")
    if res.reference:
        o = res.outcome["C2"]
        ref = ("abstained, so no findings were asserted" if o["abstained"] else
               ("no unsupported findings" if not o["unsupported"] else "unsupported: " + ", ".join(o["unsupported"])))
        ui.html_(f'<div class="rd-explain" style="margin-top:.8rem"><div class="rd-h2">Against the radiologist</div>'
                 f'<div class="rd-muted" style="margin-top:.3rem">This sample study has its own report. Compared with it, the '
                 f'output has {ui.esc(ref)}.</div></div>')
    st.write("")
    b = st.columns(2)
    if b[0].button("Back to results", icon=":material/arrow_back:", use_container_width=True):
        flows.go("results")
    if b[1].button("New analysis", icon=":material/add:", use_container_width=True):
        flows.go("analysis")

st.write("")
n = d.naive
with st.expander(f"Original naive retrieval · report #{n.candidate.uid}" + (" (rejected)" if n.candidate.rejected else "")):
    f, i = sections.get(n.candidate.uid, (None, None))
    C.report_document(n.candidate.uid, f, i, f"Rank 1 · similarity {n.candidate.sim:.3f} · what retrieval returns without the gate")
with st.expander(f"Rejected candidates ({len(d.rejected)})"):
    if not d.rejected:
        st.caption("The gate rejected no candidate for this study.")
    for a in d.rejected:
        f, i = sections.get(a.candidate.uid, (None, None))
        st.markdown(f"**Rank {a.candidate.rank} · report #{a.candidate.uid}** · similarity {a.candidate.sim:.3f}  \n"
                    f"Rejected: it {'; '.join(a.reasons)}.")
        st.caption(" ".join(x for x in (f, i) if x) or (a.candidate.report_text or ""))
with st.expander("Candidate ranking"):
    rows = []
    for j in range(len(res.candidates)):
        a = service.assess(res, j, active)
        rows.append({"Rank": a.candidate.rank, "Report": a.candidate.uid, "Similarity": round(a.candidate.sim, 4),
                     "Decision": {"selected": "selected", "rejected": "rejected", "not_reached": "not needed",
                                  "accepted": "passes"}[a.status],
                     "Agrees": ", ".join(x for x, _ in a.agree) or "—", "Contradicts": ", ".join(x for x, _ in a.contradict) or "—",
                     "Reason": "; ".join(a.reasons) or "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption(f"Gate rules (frozen): reject a report that states a finding with image probability < {res.settings.tau_pos}, "
               f"or describes a normal study while a pathology exceeds {res.settings.tau_abn}. Report labels come from the "
               "rule-based NLP labeler.")
