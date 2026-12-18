"""Page 3 — Retrieval Demonstration: naive top-K vs pathology-gated selection, candidate by candidate."""

from __future__ import annotations

import numpy as np
import streamlit as st

from radai import artifacts as art, ui
from radai.paths import get_paths
from radai.retrieval_demo import Settings

P = get_paths()
ui.hero("Retrieval demonstration · validation studies",
        "Why was each historical report kept, re-ranked or rejected?",
        "The query study's frozen BiomedCLIP embedding retrieves its nearest TRAIN studies with FAISS (inner product on unit "
        "vectors = cosine). The pipeline's own gating code then decides; this page only explains the decision. Queries come from "
        "the validation split or from your upload — test studies stay sealed.")

try:
    eng = ui.r_demo_engine(P)
except art.ArtifactMissing as e:
    ui.missing(e, "The retrieval demo needs the private TRAIN library and validation artifacts")
    st.stop()
except RuntimeError as e:
    st.error(str(e), icon=":material/block:")
    st.stop()

fz = eng.frozen_settings()
au = eng.audit
st.markdown(" ".join([
    ui.badge(f"library = {au['library_size']:,} TRAIN studies", "ok" if au["library_equals_train_split"] else "bad"),
    ui.badge(f"held-out uids in index: {au['val_or_test_uids_in_library']}", "ok" if au["val_or_test_uids_in_library"] == 0 else "bad"),
    ui.badge("design: " + {"image_to_image": "image → image", "image_to_text": "image → text", "fused": "fused"}.get(eng.frozen['retrieval']['design'], eng.frozen['retrieval']['design']), "neutral"),
    ui.badge("report text: local private cache" if eng.texts else "report text unavailable (labels only)", "neutral"),
]), unsafe_allow_html=True)
st.write("")

# --- controls ----------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("##### Query")
    upload = st.session_state.get("upload_result")
    srcs = ["Validation study"] + (["My uploaded study"] if upload else [])
    src = st.radio("Source", srcs, key="rq_src", label_visibility="collapsed")
    if "rq_uid" not in st.session_state:
        st.session_state.rq_uid = eng.val_uids[0]
    if src == "Validation study":
        c1, c2 = st.columns(2)
        if c1.button("Random", use_container_width=True, icon=":material/shuffle:"):
            st.session_state.rq_uid = str(np.random.default_rng().choice(eng.val_uids))
        if c2.button("Abstention", use_container_width=True, icon=":material/do_not_disturb_on:",
                     help="Jump to a validation study where the frozen C2 gate rejects every candidate"):
            ab = eng.frozen_c2_abstentions()
            if ab:
                st.session_state.rq_uid = str(np.random.default_rng().choice(ab))
        st.selectbox("Validation study uid", eng.val_uids, key="rq_uid")
    st.markdown("##### Gate settings")
    use_frozen = st.toggle("Use frozen configuration", value=True, key="rq_frozen")
    if use_frozen:
        s = fz
        st.caption(f"K = {s.k} · τ_pos = {s.tau_pos} · τ_abn = {s.tau_abn} · α = {s.alpha} · θ = {s.theta:.3f}")
    else:
        s = Settings(
            k=st.slider("K (candidates)", 1, int(eng.frozen["k_max"]), 5),
            tau_pos=st.slider("τ_pos (reject POS claim if p below)", 0.0, 1.0, fz.tau_pos, 0.05),
            tau_abn=st.slider("τ_abn (reject normal report if any p above)", 0.0, 1.0, fz.tau_abn, 0.05),
            alpha=st.slider("α (B: weight on similarity)", 0.0, 1.0, 0.5, 0.25),
            theta=None, frozen=False)

if not use_frozen:
    ui.note("<b>Exploratory settings.</b> These are not the frozen configuration and are not results: they illustrate how the "
            "algorithms behave. A never abstains here (θ = ∞).", warn=True)

if src == "Validation study":
    uid = st.session_state.rq_uid
    i = eng.val_uids.index(uid)
    res = eng.run(eng.val_emb[i], s, val_uid=uid)
    title = f"Validation study {uid}"
else:
    res = eng.run(upload["emb"], s, probs=upload["probs"])
    title = "Your uploaded study"

# --- decisions summary ------------------------------------------------------------------------------
st.markdown(f"#### {ui.esc(title)}")
names = {"C1": "C1 · naive top-1", "C2": "C2 · hard gate", "A": "A · contradiction score", "B": "B · rerank"}
cols = st.columns(4)
for col, (strat, j) in zip(cols, res.chosen.items(), strict=True):
    with col:
        if j < 0:
            ui.card(names[strat], "Abstain", sub="every candidate rejected · no report returned" if strat == "C2" else res.reasons[strat], accent=strat == "C2")
        else:
            c = res.candidates[j]
            sub = f"train uid {c.uid} · cos {c.sim:.4f}"
            o = res.outcome.get(strat)
            if o and not o["abstained"]:
                sub += (f"<br>unsupported: <b>{', '.join(o['unsupported']) or 'none'}</b>"
                        + (f"<br>contradicted by reference: <b>{', '.join(o['contradicted'])}</b>" if o["contradicted"] else ""))
            ui.card(names[strat], f"Rank {c.rank}", sub=sub, accent=strat == "C2")

if res.chosen["C2"] < 0:
    ui.note("<b>Abstention.</b> The gate rejected every retrieved report, so RAD-AI returns <b>no report</b> rather than a rejected "
            "one. In the frozen test run C2 abstained on 14.3% of studies.")

left, right = st.columns([1.15, 1])
with left:
    st.markdown("##### Predicted probabilities (query image)")
    act = set(eng.frozen["active_labels"])
    rows = sorted(((lab, p) for lab, p in res.probs.items() if lab in act), key=lambda x: -x[1])
    st.markdown("".join(
        f'<span class="rad-chip{" POS" if p > s.tau_abn else ""}">{ui.esc(lab)} {p:.2f}'
        f'{" ▲" if p > s.tau_abn else " ▼" if p < s.tau_pos else ""}</span>' for lab, p in rows), unsafe_allow_html=True)
    st.caption(f"Gate-active labels only. ▲ above τ_abn ({s.tau_abn}) · ▼ below τ_pos ({s.tau_pos}).")
with right:
    if res.reference:
        st.markdown("##### Reference report (ground truth for this study)")
        st.markdown(ui.chips(res.reference["states"]), unsafe_allow_html=True)
        if res.reference["report_text"]:
            with st.expander("Reference report text"):
                st.markdown(f'<div class="rad-report">{ui.esc(res.reference["report_text"])}</div>', unsafe_allow_html=True)

# --- candidates -------------------------------------------------------------------------------------
st.markdown(f"##### Retrieved candidates (top {s.k})")
for j, c in enumerate(res.candidates):
    tags = []
    for strat, ch in res.chosen.items():
        if ch == j:
            tags.append(ui.badge(f"selected by {strat}", "sel"))
    tags.insert(0, ui.badge("C2: REJECTED", "bad") if c.rejected else ui.badge("C2: accepted", "ok"))
    with st.container(border=True):
        h1, h2 = st.columns([3, 1.2])
        h1.markdown(f"**#{c.rank} · train study {ui.esc(c.uid)}** &nbsp; " + " ".join(tags), unsafe_allow_html=True)
        h2.markdown(f"<div style='text-align:right;color:#9fb0c8'>cosine <b style='color:#e6edf7'>{c.sim:.4f}</b> · "
                    f"S <b style='color:#e6edf7'>{c.score_a:.3f}</b> · B <b style='color:#e6edf7'>{c.score_b:+.2f}</b></div>",
                    unsafe_allow_html=True)
        st.markdown(ui.chips(c.states), unsafe_allow_html=True)
        why = []
        for lab, p in c.rule1:
            why.append(f"✗ <b>Rule 1</b>: report asserts <b>{ui.esc(lab)}</b> but the image gives p = {p:.2f} < τ_pos {s.tau_pos}")
        if c.rule2:
            why.append(f"✗ <b>Rule 2</b>: report claims a normal study but the image gives <b>{ui.esc(c.rule2[0])}</b> p = {c.rule2[1]:.2f} > τ_abn {s.tau_abn}")
        if not c.rejected:
            asserted = [lab for lab, st_ in c.states.items() if st_ == "POS" and lab != "No Finding"]
            ok_ = [f"{ui.esc(lab)} p = {res.probs[lab]:.2f}" for lab in asserted if lab in act]
            blind = [ui.esc(lab) for lab in asserted if lab not in act]
            msg = "✓ <b>Accepted.</b> "
            if ok_:
                msg += f"Asserted gate-active findings are supported by the image (p ≥ τ_pos {s.tau_pos}): {', '.join(ok_)}. "
            if c.states.get("No Finding") == "POS":
                msg += f"Normal report, and no gate-active pathology exceeds τ_abn {s.tau_abn}. "
            if blind:
                msg += f"Not checked (no validated classifier, invisible to the gate): {', '.join(blind)}."
            if not ok_ and not blind and c.states.get("No Finding") != "POS":
                msg += "The report asserts no definite finding the gate can check."
            why.append(msg)
        if res.reference:
            ref = res.reference["states"]
            pos = [lab for lab, st_ in c.states.items() if st_ == "POS" and lab != "No Finding"]
            uns = [lab for lab in pos if ref[lab] in ("NEG", "UNM")]
            if uns:
                why.append("Against the reference: unsupported " + ", ".join(
                    f"<b>{ui.esc(lab)}</b>{' (explicitly negated)' if ref[lab] == 'NEG' else ''}" for lab in uns))
        st.markdown("<br>".join(why), unsafe_allow_html=True)
        with st.expander("Contradiction score breakdown and report text"):
            if c.score_terms:
                st.dataframe({"term": list(c.score_terms), "contribution": [round(v, 4) for v in c.score_terms.values()]}, hide_index=True)
            st.caption("S = Σ w_c·[POS·(1−p_c) + 0.5·UNC·(1−p_c) + NEG·p_c] + normal-report term; lower is more consistent with the image.")
            if c.report_text:
                st.markdown(f'<div class="rad-report">{ui.esc(c.report_text)}</div>', unsafe_allow_html=True)
            else:
                st.caption("Report text not available in the private cache; labels shown above come from the rule-based labeler.")

st.caption("Labels on reports come from the rule-based labeler (not yet validated against manual annotation). Report text is read "
           "from the local, git-ignored private cache and is never written anywhere by the app.")
