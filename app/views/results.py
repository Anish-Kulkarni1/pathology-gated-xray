"""Retrieval Results — naive vs pathology-gated retrieval for the open case, with every decision explained.

Decisions come from the pipeline's own gating code (src/retrieval/gating.py via radai/retrieval_demo.py);
the explanations are derived from the same rejection masks, so they cannot disagree with the decision.
"""

from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from radai import cases, charts, flows, ui
from radai.paths import get_paths

P = get_paths()
case = cases.current()
ui.topbar("Retrieval Results", case)

if case is None:
    ui.h1("Retrieval results", "Open a case to compare naive and pathology-gated retrieval.")
    with ui.card("none"):
        ui.empty_state("No case open", "Analyse an uploaded study, or open a real demonstration case from the validation split.", ic="search")
        c = st.columns([1, 1, 1, 1])
        if c[1].button("New analysis", type="primary", icon=":material/add_photo_alternate:", use_container_width=True):
            flows.go("analysis")
        if c[2].button("Load demo case", icon=":material/play_circle:", use_container_width=True):
            if flows.open_demo(P):
                st.rerun()
    st.stop()

eng, err = ui.engine_or_none(P)
if eng is None:
    with ui.card("offline"):
        ui.empty_state("Retrieval library offline", f"The historical report library could not be loaded ({ui.esc(err)}). "
                       "Point RADAI_PRIVATE_DIR at the private experiment cache.", ic="database", bad=True)
    st.stop()

# --- header + search depth --------------------------------------------------------------------------------
fz = eng.frozen_settings()
act = set(eng.frozen["active_labels"])
grid = ui.c_val_grid(P)
c2v = grid[(grid.strategy == "C2") & (grid.tau_pos == fz.tau_pos) & (grid.tau_abn == fz.tau_abn)].set_index("k")
c1v = grid[grid.strategy == "C1"].iloc[0]

h = st.columns([2.2, 1.25], vertical_alignment="bottom")
with h[0]:
    tag = (ui.badge("live inference", "teal", "zap") if case.kind == "live"
           else ui.badge("precomputed demo · validation split", "neutral", "database"))
    sub = cases.DEMO_TYPES[case.demo_type][0] if case.demo_type else f"{len(case.views)} view(s) analysed this session"
    ui.html_(f'<div class="rx-h1">{ui.esc(case.title)}</div><div class="rx-h1sub">{tag} &nbsp;{ui.esc(sub)}</div>')
with h[1]:
    depth = st.segmented_control("Search depth", list(cases.DEPTHS), default=case.depth if case.depth in cases.DEPTHS else 1,
                                 format_func=cases.DEPTHS.get, key=f"rs_depth_{case.id}") or case.depth
s = cases.settings_for(eng, depth)
if depth != fz.k and depth in c2v.index:
    v = c2v.loc[depth]
    st.caption(f"Extended search is not the evaluated configuration. On validation it answered {v.coverage:.1%} of studies with an "
               f"unsupported-finding rate of {v.halluc_U_study_rate_ans:.3f} (naive {c1v.halluc_U_study_rate_ans:.3f}); "
               "it was not run on the test set.")
if case.meta.get("in_range") is False:
    ui.note(f"<b>Unusual image.</b> This upload is further from every library study than 99% of validation studies "
            f"(cosine {case.meta['nearest']:.3f} vs {case.meta['q01']:.3f}); retrieval and gate decisions are unreliable for it.", warn=True)
res = cases.run(eng, case, depth)
cands = res.candidates
ci1, ci2 = res.chosen["C1"], res.chosen["C2"]
naive, gated = cands[ci1], (cands[ci2] if ci2 >= 0 else None)


def pos_findings(c) -> list[str]:
    return [lab for lab, v in c.states.items() if v == "POS" and lab != "No Finding"]


def finding_chips(c) -> str:
    out = []
    r1 = dict(c.rule1)
    if c.states.get("No Finding") == "POS":
        out.append(f'<span class="rx-chip bad">✗ normal report · {ui.esc(c.rule2[0])} p {c.rule2[1]:.2f}</span>' if c.rule2
                   else '<span class="rx-chip ok">✓ normal report</span>')
    for lab in pos_findings(c):
        if lab in r1:
            out.append(f'<span class="rx-chip bad">✗ {ui.esc(lab)} · p {r1[lab]:.2f}</span>')
        elif lab in act:
            out.append(f'<span class="rx-chip ok">✓ {ui.esc(lab)} · p {res.probs[lab]:.2f}</span>')
        else:
            out.append(f'<span class="rx-chip blind" title="No validated classifier: the gate cannot check this finding">{ui.esc(lab)} · unchecked</span>')
    out += [f'<span class="rx-chip UNC">{ui.esc(lab)}?</span>' for lab, v in c.states.items() if v == "UNC"]
    return "".join(out) or '<span class="rx-chip">no definite findings</span>'


def reasons(c) -> list[str]:
    out = [f"asserts <b>{ui.esc(lab)}</b>, but the image gives p {p:.2f} (below τ_pos {s.tau_pos})" for lab, p in c.rule1]
    if c.rule2:
        out.append(f"describes a <b>normal study</b>, but the image gives <b>{ui.esc(c.rule2[0])}</b> p {c.rule2[1]:.2f} (above τ_abn {s.tau_abn})")
    return out


# --- row 1: study + decision -------------------------------------------------------------------------------
left, right = st.columns([1, 2.15], gap="medium")
with left, ui.card("study"):
    ui.section("Study", " + ".join(v.projection for v in case.views) or "views", "image")
    shown = [v for v in case.views if v.data is not None or v.path]
    if shown:
        from PIL import Image

        first = shown[0]
        st.image(Image.open(io.BytesIO(first.data)) if first.data else first.path, use_container_width=True, caption=first.projection)
        if len(shown) > 1:
            cs = st.columns(len(shown) - 1)
            for c, v in zip(cs, shown[1:], strict=True):
                c.image(Image.open(io.BytesIO(v.data)) if v.data else v.path, use_container_width=True, caption=v.projection)
    else:
        ui.html_('<div class="rx-img-ph" style="min-height:120px;aspect-ratio:auto;padding:1rem"><div>' + ui.icon("image", 22) + "<br><b>Image kept private</b><br>Dataset images are not "
                 "stored with the app. Export them once with <code>scripts/export_demo_images.py</code>.</div></div>")
    st.write("")
    ui.section("Predicted pathology signals", f"Gate-active labels · ticks at τ_pos {s.tau_pos} / τ_abn {s.tau_abn}", "gauge")
    rows = sorted(((lab, p) for lab, p in res.probs.items() if lab in act), key=lambda x: -x[1])
    ui.html_(ui.meters([(lab, p, charts.BAND[charts.band(p, True, s.tau_pos, s.tau_abn)], True) for lab, p in rows],
                       ticks=(s.tau_pos, s.tau_abn)))

with right:
    with ui.card("decision"):
        ui.section("Decision", f"{len(cands)} candidate report(s) retrieved from {eng.audit['library_size']:,} historical studies", "target")
        n_cls = "bad" if naive.rejected else "good"
        n_sm = ", ".join(pos_findings(naive)) or ("normal report" if naive.states.get("No Finding") == "POS" else "no definite findings")
        if gated is None:
            g_cls, g_big, g_sm = "abs", "Abstained", "No candidate passed the gate, so no report is returned."
        else:
            g_cls = "good"
            g_big = "Same report accepted" if ci2 == ci1 else f"Rank {gated.rank} selected instead"
            g_find = ", ".join(pos_findings(gated)) or ("normal report" if gated.states.get("No Finding") == "POS" else "no definite findings")
            g_sm = f"library study {ui.esc(gated.uid)} · cosine {gated.sim:.3f} · " + ("asserts " + g_find if pos_findings(gated) else g_find)
        ui.html_(
            f'<div class="rx-dec"><div class="side {n_cls}"><div class="lb">{ui.icon("search", 13)} Naive retrieval</div>'
            f'<div class="big">{"Rejected by gate" if naive.rejected else "Top match"} · study {ui.esc(naive.uid)}</div>'
            f'<div class="sm">cosine {naive.sim:.3f} · asserts {ui.esc(n_sm)}</div></div>'
            f'<div class="arrow">{ui.icon("arrow", 22)}</div>'
            f'<div class="side {g_cls}"><div class="lb">{ui.icon("shield", 13)} Pathology-gated</div>'
            f'<div class="big">{g_big}</div><div class="sm">{g_sm}</div></div></div>')
        if naive.rejected:
            why = "; ".join(reasons(naive))
            tail = (" No candidate passed, so the system <b>abstains</b> rather than return a contradicted report." if gated is None
                    else f" The gate moved down the list and selected <b>rank {gated.rank}</b>, whose checkable findings agree with the image.")
            msg = f"The naive report was rejected: it {why}.{tail}"
        else:
            sup = [f"{lab} (p {res.probs[lab]:.2f})" for lab in pos_findings(naive) if lab in act]
            msg = ("The naive report passed every check: " + (f"its findings {', '.join(sup)} are supported by the image."
                   if sup else "it asserts no finding the image contradicts."))
        ui.html_(f'<div class="rx-reason"><div class="ic">{ui.icon("info", 16)}</div><div>{msg}</div></div>')

    a, b = st.columns(2, gap="medium")
    for col, title, c, key in ((a, "Naive top report", naive, "n"), (b, "Gated output", gated, "g")):
        with col, ui.card(f"rep_{key}"):
            ui.html_(f'<div class="rx-colhead"><span class="dot" style="background:{charts.COND_COLOR["C1" if key == "n" else "C2"]}"></span>{title}</div>')
            if c is None:
                ui.html_('<div class="rx-out abs"><div class="tt">' + ui.icon("ban", 16) + " No report returned</div>"
                         '<div class="rx-why">Abstention is a deliberate output: returning a report that contradicts the image '
                         "would add hallucinated findings.</div></div>")
            else:
                ui.html_(f'<div class="rx-colsub">Library study {ui.esc(c.uid)} · rank {c.rank} · cosine {c.sim:.4f}</div>{finding_chips(c)}')
                ui.html_(f'<div class="rx-report">{ui.esc(c.report_text)}</div>' if c.report_text
                         else '<div class="rx-why">Report text not available in the local cache.</div>')

# --- experiment outcome (demo cases have a reference report) ------------------------------------------------
if res.reference:
    with ui.card("outcome"):
        ui.section("Outcome against the radiologist's report", "Reference labels from the rule-based labeler · precomputed validation case", "check")
        o1, o2 = res.outcome["C1"], res.outcome["C2"]

        def block(name: str, o: dict) -> str:
            if o["abstained"]:
                body, cls = "Abstained · asserted no findings, so none can be unsupported", "abs"
            elif not o["unsupported"]:
                body, cls = "No unsupported findings", "good"
            else:
                body = "Unsupported: <b>" + ui.esc(", ".join(o["unsupported"])) + "</b>"
                if o["contradicted"]:
                    body += "<br>Explicitly contradicted: <b>" + ui.esc(", ".join(o["contradicted"])) + "</b>"
                cls = "bad"
            return f'<div class="side {cls}"><div class="lb">{name}</div><div class="sm" style="margin-top:.3rem">{body}</div></div>'

        ui.html_('<div class="rx-dec" style="grid-template-columns:1fr 1fr 1.3fr">' + block("Naive output", o1) + block("Gated output", o2)
                 + '<div class="side"><div class="lb">Radiologist report labels</div><div style="margin-top:.35rem">'
                 + ui.chips(res.reference["states"]) + "</div></div></div>")
        if res.reference["report_text"]:
            with st.expander("Reference report"):
                ui.html_(f'<div class="rx-report">{ui.esc(res.reference["report_text"])}</div>')

# --- candidate ranking ------------------------------------------------------------------------------------
with ui.card("rank"):
    ui.section("Candidate ranking", "Most similar historical studies, in retrieval order, with the gate's decision on each", "layers")
    rows = []
    for j, c in enumerate(cands):
        reached = ci2 < 0 or j <= ci2
        if j == ci2:
            dec, cls = ui.badge("selected", "sel", "check"), "sel"
        elif c.rejected and reached:
            dec, cls = ui.badge("rejected", "bad", "x"), "rej"
        elif not reached:
            dec, cls = ui.badge("not needed", "neutral"), ""
        else:
            dec, cls = ui.badge("accepted", "ok", "check"), ""
        tags = (ui.badge("naive pick", "neutral") + " " if j == ci1 else "")
        expl = ("Rejected: it " + "; ".join(reasons(c)) + ".") if c.rejected else "Compatible with the image profile."
        if not reached:
            expl = "A higher-ranked candidate was already accepted."
        pct = max(0.0, min(1.0, (c.sim - 0.85) / 0.15))
        rows.append(
            f'<tr class="{cls}"><td class="rk">#{c.rank}</td><td>study <b>{ui.esc(c.uid)}</b><br>{tags}</td>'
            f'<td class="sm"><div class="rx-sim" style="margin:0"><div class="tr"><div class="fl" style="width:{100 * pct:.0f}%"></div></div>'
            f'<b>{c.sim:.4f}</b></div></td><td>{finding_chips(c)}</td><td>{dec}<div class="rx-why">{expl}</div></td></tr>')
    ui.html_('<table class="rx-ctab"><thead><tr><th>Rank</th><th>Library study</th><th>Similarity</th><th>Findings · compatibility</th>'
             '<th>Gate decision</th></tr></thead><tbody>' + "".join(rows) + "</tbody></table>")
    st.caption("✓ supported by the image · ✗ contradicted (exact probability shown) · unchecked = no validated classifier for that finding · "
               "? = uncertain mention. Report labels come from the rule-based labeler.")
    with st.expander("Alternative selectors (contradiction score A, rerank B)"):
        st.dataframe(pd.DataFrame([{"rank": c.rank, "library study": c.uid, "cosine": round(c.sim, 4),
                                    "contradiction score S": round(c.score_a, 3), "rerank score": round(c.score_b, 3),
                                    "chosen by A": res.chosen["A"] == j, "chosen by B": res.chosen["B"] == j}
                                   for j, c in enumerate(cands)]), hide_index=True, use_container_width=True)
        st.caption("Evaluated alongside the hard gate. With K = 1 both return the naive report by construction.")
