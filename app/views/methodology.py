"""Page 5 — Methodology: how the system works, the frozen protocol, and its limitations."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from radai import artifacts as art, ui
from radai.paths import get_paths

P = get_paths()
ui.hero("Methodology", "Frozen encoders, a linear probe, a rule-based labeler and a gate",
        "No model in this project is trained end to end. The only learned parameters are per-label logistic regressions on "
        "frozen BiomedCLIP embeddings; the 'generator' returns a retrieved historical report verbatim.")

DIAGRAM = """
digraph G {
  rankdir=TB; bgcolor="transparent"; pad=0.2; nodesep=0.5; ranksep=0.35;
  node [shape=box style="rounded,filled" fillcolor="#132341" color="#3a4d70" fontcolor="#e6edf7" fontname="Helvetica" fontsize=12 margin="0.2,0.1"];
  edge [color="#6f819b" arrowsize=0.7];
  img [label="Chest X-ray views\\n(frontal / lateral)"];
  enc [label="Frozen BiomedCLIP\\nViT-B/16 image encoder"];
  agg [label="Study embedding\\nper-projection mean → mean"];
  lr  [label="Logistic regression ×11\\np(finding | image)"];
  idx [label="FAISS IndexFlatIP\\nTRAIN studies only"];
  cand[label="Top-K candidate\\nreports"];
  nlp [label="Rule-based labeler\\nPOS / NEG / UNC / UNM"];
  gate[label="Gate / score / rerank\\nC2 · A · B" fillcolor="#1f3a66" color="#4f9cf7"];
  out [label="Report or\\nABSTAIN" fillcolor="#1f3a66" color="#4f9cf7"];
  img -> enc -> agg; agg -> lr; agg -> idx -> cand -> nlp -> gate; lr -> gate; gate -> out;
  {rank=same; lr; idx}
}
"""
_l, mid, _r = st.columns([1, 2, 1])
with mid:
    st.graphviz_chart(DIAGRAM, use_container_width=True)

t = st.tabs(["Components", "Experimental protocol", "Frozen configuration", "Metrics", "Limitations", "Post-run audit"])
with t[0]:
    a, b = st.columns(2)
    with a:
        st.markdown("""
**Frozen BiomedCLIP.** `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, loaded through open_clip, in eval mode with
gradients disabled (checked by a unit test and at run time). Each view gives a 512-d vector; views are L2-normalised, averaged
within each projection, re-normalised, averaged across projections and re-normalised into one study embedding.

**Logistic regression.** One independent, class-balanced `LogisticRegression` per CheXpert label on standardised study embeddings.
Targets are masked: only definite POS (1) and NEG (0) reports train a label; uncertain and unmentioned are excluded. C is chosen per
label by validation log-loss. Labels with too few definite negatives get no classifier. A label is gate-active only with validation
AUROC ≥ 0.65.

**Rule-based NLP labeler.** Sentence splitting → synonym/regex matching for 14 CheXpert categories → NegEx-style negation with
scope terminators → uncertainty triggers ("may", "possible", "likely", "cannot be excluded") → report aggregation with priority
POS > UNC > NEG; unmentioned stays UNM. A conservative, label-specific table handles normal phrases; generic "no acute disease"
never sets a label negative.
""")
    with b:
        st.markdown("""
**FAISS retrieval.** `IndexFlatIP` over unit vectors (inner product = cosine), exact search over the 2,678 TRAIN studies only;
a construction-time check and a saved audit confirm no validation or test study is in the index. Image→image retrieval was chosen
on validation over image→text and fused designs.

**Pathology gating.**
- **C1 naive** returns the top-1 report.
- **C2 hard gate** walks the top-K list and rejects a report that (1) asserts a gate-active finding with image probability below
  τ_pos, or (2) claims a normal study while some gate-active pathology has p above τ_abn. If all are rejected it **abstains**; a
  rejected report is never returned.
- **A contradiction score** S = Σ w_c[POS(1−p) + 0.5·UNC(1−p) + NEG·p] + normal-report term, with reliability weights
  w = (AUROC−0.5)/0.5; picks argmin S, abstains above θ.
- **B rerank** maximises α·z(similarity) − (1−α)·z(S) over the top-K; never abstains.
""")
with t[1]:
    st.markdown("""
1. Inspect the dataset; split by study uid (seeded, no labels used) **before** any labeling. Test artifacts are sealed.
2. Develop and run the labeler; draw the 50-report annotation sample from train+val only.
3. Extract frozen embeddings once on GPU; cache them.
4. Train the classifier on train; choose C, the active labels and reliability weights on validation.
5. Choose the retrieval design on validation.
6. Grid-search K, τ_pos, τ_abn, θ and α on validation with a rule fixed in advance: lowest unsupported-finding rate subject to
   coverage ≥ 0.8 and micro-F1 ≥ C1 − 0.02 (B: highest micro-F1).
7. **Freeze** the configuration and record its sha256.
8. Evaluate every condition **once** on the same 574 test studies; run the mismatch injection; compute paired study-level
   bootstrap CIs (1,000 resamples, seed 42). Test-set sweeps afterwards are descriptive only.
""")
    ui.source(P.reports / "experiment_protocol.md")
with t[2]:
    try:
        fz = art.frozen_config(P)
        sha, ok = art.frozen_sha_matches(P)
        st.markdown(f"sha256 `{sha}` " + ui.badge("matches sidecar" if ok else "MISMATCH", "ok" if ok else "bad"), unsafe_allow_html=True)
        rows = [{"condition": k, **v["params"], "selection rule": v.get("selection", "")} for k, v in fz["conditions"].items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.markdown(f"**Retrieval design:** {fz['retrieval']['design']} · **k_max:** {fz['k_max']} · "
                    f"**Gate-active labels:** {', '.join(fz['active_labels'])}")
        with st.expander("Raw frozen_config.yaml"):
            st.code(P.frozen_config.read_text(), language="yaml")
        ui.source(P.frozen_config)
    except art.ArtifactMissing as e:
        ui.missing(e, "Frozen configuration")


def _doc(name: str) -> None:
    p = P.reports / name
    if p.is_file():
        st.markdown(p.read_text())
        ui.source(p)
    else:
        st.info(f"`reports/{name}` not found.")


with t[3]:
    _doc("metrics_definitions.md")
with t[4]:
    ui.note("<b>Main limitations at a glance.</b> The same rule-based labeler creates training targets, gate inputs and evaluation "
            "labels, and its manual validation is still pending. No patient IDs are available. Rare labels have very few test "
            "positives. The A and B alternatives were frozen at identity configurations. Probabilities are not calibrated to "
            "prevalence. BLEU/ROUGE-L are lexical only.", warn=True)
    try:
        status = art.labeler_status(P)
        st.markdown(f"Labeler validation status: **{ui.esc(status.get('status'))}**")
    except art.ArtifactMissing:
        pass
    _doc("limitations.md")
with t[5]:
    _doc("postrun_audit.md")
