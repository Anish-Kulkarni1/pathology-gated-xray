"""About — what RAD-AI does, the model card, the frozen build and the research documentation."""

from __future__ import annotations

import streamlit as st

from radai import artifacts as art, cases, ui
from radai.paths import get_paths

P = get_paths()
ui.topbar("About", cases.current())
ui.h1("About RAD-AI", "Intelligent chest X-ray report retrieval with a pathology safety gate.")

FLOW = [
    ("image", "Study", "Frontal and lateral views of one examination"),
    ("brain", "Encode", "Frozen BiomedCLIP, 512-d per view, combined per study"),
    ("gauge", "Predict", "Logistic regressions give 14 pathology probabilities"),
    ("search", "Retrieve", "FAISS finds the most similar historical studies"),
    ("shield", "Gate", "Reports contradicting the predictions are rejected"),
    ("file", "Report", "The compatible report is returned, or none"),
]
ui.html_('<div class="rx-flow">' + "".join(
    f'<div class="rx-step"><div class="n">STEP {i}</div><div class="ic">{ui.icon(ic, 20)}</div><div class="tt">{t}</div><div class="dt">{d}</div></div>'
    for i, (ic, t, d) in enumerate(FLOW, 1)) + "</div>")
st.write("")

fz = ui.c_frozen(P)
a, b, c = st.columns(3, gap="medium")
with a, ui.card("ab_model"):
    ui.section("Model card", "No model is trained end to end", "brain")
    ui.html_(ui.kv([("Image encoder", "BiomedCLIP ViT-B/16 (frozen)"), ("Embedding", "512-d, L2-normalised"),
                    ("Classifier", "per-label logistic regression"), ("Training targets", "definite labels from reports"),
                    ("Gate-active labels", f"{len(fz['active_labels'])} of 14"), ("Report generator", "none · retrieved verbatim")]))
with b, ui.card("ab_gate"):
    ui.section("The pathology gate", "A retrieved report is rejected when…", "shield")
    p = fz["conditions"]["C2"]["params"]
    ui.html_(ui.kv([("Finding unsupported", f"p &lt; τ_pos = {p['tau_pos']}"),
                    ("Normal report contradicted", f"p &gt; τ_abn = {p['tau_abn']}"),
                    ("Candidates checked", f"K = {p['k']}"),
                    ("All rejected", "abstain"),
                    ("Checkable labels", f"{len(fz['active_labels'])} of 14")]))
with c, ui.card("ab_build"):
    ui.section("Frozen build", "Selected on validation, then tested once", "lock")
    sha, ok = art.frozen_sha_matches(P)
    try:
        ts = str(art.run_record(P)["runs"][-1]["timestamp"])[:16].replace("T", " ")
    except (art.ArtifactMissing, KeyError, IndexError):
        ts = "—"
    ui.html_(ui.kv([("Configuration hash", f"<code>{sha[:14]}…</code>"), ("Hash check", ui.badge("verified" if ok else "mismatch", "ok" if ok else "bad")),
                    ("Test evaluation", ts), ("Dataset", "IU X-Ray (public)"),
                    ("Retrieval library", "2,678 training studies"), ("Code", "src/ · experiments/")]))

st.write("")
a, b = st.columns([1, 1], gap="medium")
with a, ui.card("ab_lim"):
    ui.section("Limitations", "Read before interpreting any output", "alert")
    st.markdown("""
- **Not a medical device.** Outputs are research model outputs, never diagnoses.
- **Weak labels.** One rule-based labeler produces training targets, gate inputs and evaluation labels; its manual validation is pending.
- **Coverage trade-off.** The gate reduces unsupported findings mostly by abstaining.
- **Uncalibrated probabilities.** Balanced class weights inflate probabilities relative to prevalence.
- **Rare findings** have few examples and some labels cannot be checked by the gate.
- **No patient IDs** in the public release; splits are by study.
""")
with b, ui.card("ab_docs"):
    ui.section("Research documentation", "Full definitions, protocol and audit", "file")
    for name, title in [("metrics_definitions.md", "Metric definitions"), ("experiment_protocol.md", "Experimental protocol"),
                        ("limitations.md", "Limitations (full)"), ("postrun_audit.md", "Post-run technical audit")]:
        path = P.reports / name
        if path.is_file():
            with st.expander(title):
                st.markdown(path.read_text())
    with st.expander("Frozen configuration (YAML)"):
        st.code(P.frozen_config.read_text(), language="yaml")

ui.html_(f'<div class="rx-legal" style="margin-top:1rem">{ui.DISCLAIMER} Dataset images and report text stay in the local private '
         "cache and are never part of the code repository.</div>")
