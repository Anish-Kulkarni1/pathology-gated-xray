"""About — the research question, how RAD-AI works, the dataset, limitations and the medical disclaimer."""

from __future__ import annotations

import streamlit as st

from radai import artifacts as art, components as C, ui
from radai.paths import get_paths

P = get_paths()
fz = ui.c_frozen(P)
g = fz["conditions"]["C2"]["params"]
summ = ui.guarded(ui.c_summary, "Dataset summary") or {}
sc = summ.get("split_counts", {})
ds = (f"{summ['usable_studies']:,} usable studies, {summ['usable_images']:,} images, split by study into "
      f"{sc['train']:,} train, {sc['val']:,} validation and {sc['test']:,} test" if summ else "see results/dataset_summary.json")

C.title("About RAD-AI",
        "A research prototype for chest X-ray report retrieval, built to test whether a pathology gate reduces "
        "retrieval-induced hallucinations.", kicker="About")

a, b = st.columns(2, gap="large")
with a:
    C.h2("Research question")
    st.markdown("When a retrieval system returns a mismatched historical radiology report, can filtering candidates with "
                "pathology labels predicted from the image reduce the findings it hallucinates?")
    st.caption("Retrieval-induced hallucinations are operationalised as unsupported findings: positive findings in the "
               "returned report that the reference report does not state, as labelled by our rule-based pathology labeler. "
               "They are not independently adjudicated clinical errors.")
with b:
    C.h2("The problem")
    st.markdown("Retrieval-based report generation copies the report of the most similar past study. When that study differs "
                "clinically, its findings are copied too: the output asserts pathology the patient may not have.")
    st.caption("RAD-AI retrieves an existing historical report verbatim, or abstains. It does not generate a new report "
               "or rewrite report text.")

ui.html_('<div class="rd-rule"></div>')
C.h2("How it works", "Every stage is frozen or fixed in advance; only the per-label classifiers were trained")
FLOW = [("image", "X-ray study", "Frontal and/or lateral views"),
        ("brain", "BiomedCLIP", "Frozen ViT-B/16 → 512-d embedding per view, averaged per projection"),
        ("gauge", "Classifier", "Available pathology probabilities across 14 findings; unclassified findings are marked not assessed."),
        ("search", "FAISS retrieval", f"Most similar of {sc.get('train', 0):,} training studies"),
        ("shield", "Pathology gate", "Reject retrieved reports that conflict with image-predicted pathology probabilities."),
        ("file", "Report", "Existing historical report, returned verbatim, or abstain")]
ui.html_('<div class="rx-flow">' + "".join(
    f'<div class="rx-step"><div class="n">STEP {i}</div><div class="ic">{ui.icon(ic, 20)}</div><div class="tt">{t}</div><div class="dt">{d}</div></div>'
    for i, (ic, t, d) in enumerate(FLOW, 1)) + "</div>")
st.write("")

COMPONENTS = [
    ("BiomedCLIP", "A vision–language model pretrained on biomedical image–text pairs, used frozen (no fine-tuning). "
                   "View embeddings are L2-normalised, averaged within each projection, then across projections."),
    ("Pathology classifier", "Independent class-balanced logistic regressions on the study embedding, trained only on definite "
                             f"positive/negative labels. {len(fz['active_labels'])} of 14 have validation AUROC ≥ 0.65 and are "
                             "used by the gate; three findings lack enough examples for any classifier."),
    ("FAISS retrieval", "Exact inner-product search over unit vectors (cosine similarity) against training studies only; "
                        "image-to-image retrieval was chosen on validation over image-to-text."),
    ("Pathology gate", f"Reject a candidate that states a finding with image probability below {g['tau_pos']}, or that describes "
                       f"a normal study while a pathology exceeds {g['tau_abn']}. If every candidate is rejected, abstain."),
    ("Rule-based NLP labeler", "Sentence splitting, synonym matching, negation and uncertainty detection map each report to "
                               "positive / negative / uncertain / unmentioned for 14 CheXpert categories."),
    ("IU X-Ray dataset", f"Public Indiana University chest X-ray collection: {ds}. No patient identifiers are released."),
]
cols = st.columns(3, gap="medium")
for i, (t, d) in enumerate(COMPONENTS):
    with cols[i % 3]:
        ui.html_(f'<div class="rd-explain" style="margin-bottom:1rem;min-height:196px"><div class="rd-h2">{t}</div>'
                 f'<div class="rd-muted" style="font-size:.86rem;margin-top:.35rem">{d}</div></div>')

ui.html_('<div class="rd-rule"></div>')
a, b = st.columns([1.3, 1], gap="large")
with a:
    C.h2("Limitations")
    st.markdown("""
- **Weak labels.** One rule-based labeler produces training targets, gate inputs and evaluation labels; its manual validation is pending.
- **Coverage trade-off.** On the test set the gate lowered unsupported findings mainly by abstaining.
- **Uncalibrated probabilities.** Balanced class weights push probabilities up relative to prevalence.
- **Rare findings** have few examples, and some findings cannot be checked by the gate.
- **Small, single-source dataset** with no patient identifiers; results may not transfer to other hospitals.
- **Lexical metrics** (BLEU, ROUGE-L) measure wording overlap, not clinical correctness.
""")
with b:
    C.h2("Medical disclaimer")
    ui.html_('<div class="rd-explain" style="border-color:#f2e2bd;background:#fffcf6"><div class="rd-muted" style="font-size:.88rem;color:#5b4a1f">'
             "RAD-AI is an academic research prototype. It is <b>not a medical device</b>, has not been clinically validated, and "
             "its outputs are not diagnoses. Retrieved reports describe other patients' historical studies. Do not use RAD-AI "
             "for patient care or clinical decisions.</div></div>")
    st.write("")
    sha, ok = art.frozen_sha_matches(P)
    st.caption(f"Frozen build `{sha[:12]}` · hash {'verified' if ok else 'MISMATCH'}")
    with st.expander("Research documentation"):
        for name, label in [("metrics_definitions.md", "Metric definitions"), ("experiment_protocol.md", "Experimental protocol"),
                            ("limitations.md", "Limitations (full)"), ("postrun_audit.md", "Post-run audit")]:
            path = P.reports / name
            if path.is_file():
                with st.popover(label, use_container_width=True):
                    st.markdown(path.read_text())
