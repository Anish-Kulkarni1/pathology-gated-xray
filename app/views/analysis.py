"""Page 2 — X-ray Analysis: frozen BiomedCLIP + the saved logistic-regression classifier on an upload.

Live inference is enabled only when both artifacts pass verification (see radai/inference.py).
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import streamlit as st

from radai import artifacts as art, charts, inference, ui
from radai.paths import get_paths

P = get_paths()
ui.hero("X-ray analysis · live inference with the frozen models",
        "Pathology probabilities for an uploaded chest X-ray",
        "Upload one study (one or more views of the same patient and date). Each image is embedded by the frozen BiomedCLIP "
        "encoder, the views are aggregated exactly as in the experiment, and the saved per-label logistic regressions "
        "produce 14 probabilities. Research prototype only — not for diagnosis.")

# --- verification panel ---------------------------------------------------------------------------
enc = inference.check_encoder(P)
try:
    clf, chk = ui.r_classifier(P)
except art.ArtifactMissing as e:
    clf, chk = None, inference.ClassifierCheck(False, notes=[str(e)])

with st.container(border=True):
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Image encoder** {ui.badge('ready' if enc.ok else 'unavailable', 'ok' if enc.ok else 'bad')}", unsafe_allow_html=True)
        st.caption(f"`{enc.model_id}` via open_clip; frozen weights, eval mode, no gradients. "
                   "Runs in a separate process and re-checks frozen state and the 512-d output on every run. First use downloads ~800 MB of public weights from the Hugging Face Hub.")
        for n in enc.notes:
            st.caption(f"⚠ {n}")
    with b:
        st.markdown(f"**Classifier** {ui.badge('verified' if chk.ok else 'not verified', 'ok' if chk.ok else 'bad')}", unsafe_allow_html=True)
        if chk.sha256:
            st.caption(f"sha256 `{chk.sha256[:16]}…` {'matches' if chk.sha256 == chk.sha_expected else 'does NOT match'} the frozen config.")
        if chk.reproduces_val_probs is not None:
            st.caption(f"Reproduces the saved validation probabilities: {'yes' if chk.reproduces_val_probs else 'no'} "
                       f"(max |Δ| = {chk.max_abs_diff:.1e}).")
        for n in chk.notes:
            st.caption(f"⚠ {n}")

live = enc.ok and chk.ok
if not live:
    st.error("Live inference is disabled because the artifacts above could not be verified. No predictions are shown rather "
             "than unverified ones. Set `RADAI_PRIVATE_DIR` to a copy of the experiment cache (it must contain "
             "`models/classifier.pkl`, and ideally `emb/val_image.npy` + `probs/val_probs.npy`).", icon=":material/block:")
    st.stop()

# --- upload ----------------------------------------------------------------------------------------
files = st.file_uploader("Chest X-ray image(s) of ONE study (PNG or JPEG)", type=["png", "jpg", "jpeg"], accept_multiple_files=True)
if not files:
    ui.note("The classifier was trained on IU X-Ray PNGs (frontal and lateral views). Images from other sources may fall outside that "
            "distribution; the page reports how close the upload is to the training studies.")
    st.stop()

from PIL import Image  # noqa: E402

projections = []
cols = st.columns(max(3, min(len(files), 4)))
for i, f in enumerate(files):
    with cols[i % len(cols)]:
        try:
            im = Image.open(io.BytesIO(f.getvalue()))
            st.image(im, caption=f"{f.name} · {im.size[0]}×{im.size[1]} {im.mode}", use_container_width=True)
        except Exception as e:  # noqa: BLE001 - shown to the user
            st.error(f"{f.name}: not a readable image ({e})")
            st.stop()
        projections.append(st.radio("Projection", ["Frontal", "Lateral"], key=f"proj_{i}_{f.name}", horizontal=True))

key = tuple((f.name, f.size, p) for f, p in zip(files, projections, strict=True))
if st.button("Run frozen BiomedCLIP + classifier", type="primary", icon=":material/play_arrow:"):
    with st.status("Running inference…", expanded=True) as s:
        st.write("Embedding views with frozen BiomedCLIP (separate process)…")
        try:
            encoded = inference.encode_study(P, [(f.getvalue(), f.name, p) for f, p in zip(files, projections, strict=True)])
        except inference.EncoderError as e:
            s.update(label="Encoder failed", state="error")
            st.code(str(e))
            st.stop()
        st.write(f"Study embedding: {encoded.meta['dim']}-d, unit norm {encoded.meta['study_norm']:.4f}, "
                 f"{encoded.meta['n_views']} view(s), device {encoded.meta['device']}.")
        probs = clf.predict_proba(encoded.study_emb[None, :])[0]
        st.session_state["upload_result"] = {"key": key, "emb": encoded.study_emb, "probs": probs, "meta": encoded.meta,
                                             "names": [f.name for f in files]}
        s.update(label="Inference complete", state="complete", expanded=False)

res = st.session_state.get("upload_result")
if not res or res["key"] != key:
    st.stop()

# --- results ---------------------------------------------------------------------------------------
fz = ui.c_frozen(P)
cl = ui.c_classifier_table(P)
auroc = dict(zip(cl.label, cl.val_auroc, strict=True))
active = set(fz["active_labels"])
c2 = fz["conditions"]["C2"]["params"]
from src.data.schema import LABELS  # noqa: E402

probs = {lab: float(res["probs"][i]) for i, lab in enumerate(LABELS)}

st_ = art.private_status(P)
nb = None
if st_.has("train_image_emb"):
    nb = inference.neighbour_check(res["emb"], np.load(st_.present["train_image_emb"]),
                                   np.load(st_.present["val_image_emb"]) if st_.has("val_image_emb") else None)

k = st.columns(4)
path_probs = {lab: v for lab, v in probs.items() if lab in active}
top = max(path_probs, key=path_probs.get)
with k[0]:
    ui.card("Highest gate-active probability", f"{path_probs[top]:.2f}", sub=ui.esc(top))
with k[1]:
    ui.card("Above τ_abn", f"{sum(v > c2['tau_abn'] for v in path_probs.values())}", sub=f"active labels with p > {c2['tau_abn']}: a 'normal' report would be rejected")
with k[2]:
    ui.card("Below τ_pos", f"{sum(v < c2['tau_pos'] for v in path_probs.values())}", sub=f"active labels with p < {c2['tau_pos']}: a report asserting them would be rejected")
with k[3]:
    if nb:
        ui.card("Nearest TRAIN study", f"{nb.top1:.3f}", sub=f"cosine; validation studies: median {nb.reference_median:.3f}, 1st pct {nb.reference_q01:.3f}")
if nb and not nb.in_range:
    ui.note("<b>Out-of-distribution warning.</b> This image is further from every training study than 99% of validation studies are. "
            "The probabilities below are unlikely to be meaningful.", warn=True)

st.plotly_chart(charts.probability_bars(probs, active, auroc, c2["tau_pos"], c2["tau_abn"]), use_container_width=True,
                config={"displayModeBar": False})
ui.note("<b>How to read these numbers.</b> Each bar is an independent logistic regression trained with balanced class weights, so "
        "probabilities are inflated relative to disease prevalence (e.g. mean validation p for Lung Lesion is 0.60 against a "
        "prevalence of 0.13). Only blue labels are used by the gate. Grey labels either have no classifier (too few definite "
        "negatives) or failed the validation AUROC ≥ 0.65 bar (Pneumothorax, AUROC 0.39). No Finding is never gated directly.")
tbl = pd.DataFrame({"label": LABELS, "probability": [probs[lab] for lab in LABELS],
                    "val AUROC": [auroc.get(lab) for lab in LABELS],
                    "used by gate": [lab in active for lab in LABELS]})
with st.expander("Table view"):
    st.dataframe(tbl, hide_index=True, use_container_width=True)
st.page_link("views/retrieval.py", label="Retrieve reports for this study →", icon=":material/manage_search:")
ui.source(P.priv("models", "classifier.pkl"), P.frozen_config, P.results / "classifier" / "per_label.csv")
