"""New Analysis — upload one study, run the frozen encoder + saved classifier, then retrieval.

Views are embedded by frozen BiomedCLIP in a separate process with the pipeline's own preprocessing
and aggregated exactly as in the experiment (L2-normalise each view, mean within each projection,
re-normalise, mean across projections, re-normalise). The verified classifier scores the study, and
naive + gated retrieval run immediately through the pipeline's retrieval code.
"""

from __future__ import annotations

import hashlib
import io
import time

import numpy as np
import pandas as pd
import streamlit as st

from radai import artifacts as art, cases, charts, flows, inference, ui
from radai.paths import get_paths

P = get_paths()
ui.topbar("New Analysis", cases.current())
ui.h1("New analysis", "Upload the views of one chest X-ray examination, then analyse the study.")

enc = inference.check_encoder(P)
try:
    clf, chk = ui.r_classifier(P)
except art.ArtifactMissing as e:
    clf, chk = None, inference.ClassifierCheck(False, notes=[str(e)])
live = enc.ok and chk.ok
fz = ui.c_frozen(P)
c2 = fz["conditions"]["C2"]["params"]
active = set(fz["active_labels"])
MAX_VIEWS, MIN_SIDE = 4, 128

ss = st.session_state
ss.setdefault("ax_views", [])
ss.setdefault("ax_up", 0)
ss.setdefault("ax_errors", [])
ss.setdefault("ax_sel", 0)


def validate(name: str, data: bytes) -> tuple[dict | None, str | None]:
    from PIL import Image, UnidentifiedImageError

    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError) as e:
        return None, f"{name}: not a readable PNG/JPEG image ({type(e).__name__})."
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        return None, f"{name}: {w}×{h} px is too small (minimum {MIN_SIDE} px per side)."
    digest = hashlib.sha1(data).hexdigest()
    if any(v["sha"] == digest for v in ss.ax_views):
        return None, f"{name}: this image is already in the study."
    return {"name": name, "data": data, "sha": digest, "w": w, "h": h, "mode": im.mode}, None


def add_files(files) -> None:
    errs = []
    for f in files:
        if len(ss.ax_views) >= MAX_VIEWS:
            errs.append(f"{f.name}: a study can hold at most {MAX_VIEWS} views.")
            continue
        v, err = validate(f.name, f.getvalue())
        if err:
            errs.append(err)
            continue
        v["projection"] = "Frontal" if not any(x["projection"] == "Frontal" for x in ss.ax_views) else "Lateral"
        ss.ax_views.append(v)
    ss.ax_errors = errs
    ss.ax_up += 1


def signature() -> tuple:
    return tuple((v["sha"], v["projection"]) for v in ss.ax_views)


left, right = st.columns([1.05, 1.25], gap="medium")

# --- left: study input -----------------------------------------------------------------------------------
with left, ui.card("input"):
    ui.section("Study images", f"PNG or JPEG · up to {MAX_VIEWS} views of one examination", "image")
    if len(ss.ax_views) < MAX_VIEWS:
        up = st.file_uploader("Add views", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
                              key=f"ax_uploader_{ss.ax_up}", label_visibility="collapsed")
        if up:
            add_files(up)
            st.rerun()
    for e in ss.ax_errors:
        ui.note(ui.esc(e), warn=True)

    if ss.ax_views:
        from PIL import Image

        sel = min(ss.ax_sel, len(ss.ax_views) - 1)
        v = ss.ax_views[sel]
        st.image(Image.open(io.BytesIO(v["data"])), use_container_width=True,
                 caption=f"{v['projection']} · {v['name']} · {v['w']}×{v['h']} {v['mode']}")
        for i, v in enumerate(ss.ax_views):
            row = st.columns([0.6, 1.25, 0.5, 0.5, 1.45], vertical_alignment="center", gap="small")
            row[0].image(Image.open(io.BytesIO(v["data"])), use_container_width=True)
            proj = row[1].selectbox("Projection", ["Frontal", "Lateral"], index=0 if v["projection"] == "Frontal" else 1,
                                    key=f"ax_proj_{v['sha']}", label_visibility="collapsed")
            if proj != v["projection"]:
                v["projection"] = proj
                st.rerun()
            if row[2].button("", key=f"ax_view_{v['sha']}", icon=":material/visibility:", help="Show large", use_container_width=True,
                             type="primary" if i == sel else "secondary"):
                ss.ax_sel = i
                st.rerun()
            if row[3].button("", key=f"ax_rm_{v['sha']}", icon=":material/delete:", help="Remove view", use_container_width=True):
                ss.ax_views.pop(i)
                ss.ax_sel = 0
                ss.pop("ax_result", None)
                st.rerun()
            with row[4].popover("Replace", use_container_width=True, icon=":material/swap_horiz:"):
                rep = st.file_uploader("Replacement image", type=["png", "jpg", "jpeg"], key=f"ax_rep_{v['sha']}")
                if rep is not None:
                    old = ss.ax_views.pop(i)
                    nv, err = validate(rep.name, rep.getvalue())
                    if err:
                        ss.ax_views.insert(i, old)
                        ss.ax_errors = [err]
                    else:
                        nv["projection"] = old["projection"]
                        ss.ax_views.insert(i, nv)
                        ss.ax_errors = []
                    st.rerun()
        c = st.columns([1.6, 1])
        run = c[0].button("Analyse study", type="primary", icon=":material/play_arrow:", use_container_width=True, disabled=not live)
        if c[1].button("Clear study", icon=":material/restart_alt:", use_container_width=True):
            ss.ax_views, ss.ax_errors, ss.ax_sel = [], [], 0
            ss.pop("ax_result", None)
            ss.ax_up += 1
            st.rerun()
    else:
        run = False
        ui.empty_state("Add the study's views", "Drop frontal and/or lateral images above. Each view gets a projection label; "
                       "views are combined into one study representation exactly as in the experiment.", ic="upload")
        demo_col = st.columns([1, 1.4, 1])[1]
        if demo_col.button("Or open a demo case", icon=":material/play_circle:", use_container_width=True, type="tertiary"):
            if flows.open_demo(P):
                flows.go("results")

# --- right: processing + predictions -----------------------------------------------------------------------
with right, ui.card("pred"):
    ui.section("Analysis", "Frozen BiomedCLIP encoder → verified pathology classifier → retrieval", "cpu")
    res = ss.get("ax_result")
    fresh = res is not None and res["sig"] == signature() and ss.ax_views

    if run and live and ss.ax_views:
        with st.status("Analysing study…", expanded=True) as s:
            t0 = time.time()
            st.write(f"Embedding {len(ss.ax_views)} view(s) with frozen BiomedCLIP…")
            try:
                encoded = inference.encode_study(P, [(v["data"], v["name"], v["projection"]) for v in ss.ax_views])
            except inference.EncoderError as e:
                s.update(label="Encoder failed", state="error")
                st.code(str(e))
                st.stop()
            t1 = time.time()
            st.write("Scoring 14 pathology categories with the verified classifier…")
            probs = clf.predict_proba(encoded.study_emb[None, :])[0]
            nb = None
            stt = art.private_status(P)
            if stt.has("train_image_emb"):
                nb = inference.neighbour_check(encoded.study_emb, np.load(stt.present["train_image_emb"]),
                                               np.load(stt.present["val_image_emb"]) if stt.has("val_image_emb") else None)
            case = cases.Case(kind="live", title=f"Uploaded study · {time.strftime('%H:%M')}", emb=encoded.study_emb, probs=probs,
                              views=[cases.View(v["name"], v["projection"], data=v["data"]) for v in ss.ax_views],
                              meta={**encoded.meta, "encode_s": t1 - t0, "nearest": nb.top1 if nb else None,
                                    "in_range": nb.in_range if nb else None, "q01": nb.reference_q01 if nb else None})
            eng, err = ui.engine_or_none(P)
            decision = None
            if eng is not None:
                st.write("Retrieving historical reports and applying the pathology gate…")
                r = cases.run(eng, case)
                decision = {"naive": r.candidates[r.chosen["C1"]].uid, "gated": r.chosen["C2"]}
            cases.open_case(case)
            ss.ax_result = {"sig": signature(), "case_id": case.id, "decision": decision, "total_s": time.time() - t0}
            s.update(label="Analysis complete", state="complete", expanded=False)
        res, fresh = ss.ax_result, True

    if not live:
        ui.empty_state("Live inference is disabled",
                       "The encoder or the saved classifier could not be verified, so no predictions are shown rather than "
                       "unverified ones. " + ui.esc("; ".join(enc.notes + chk.notes)) +
                       "<br>Demo cases still work from the precomputed experiment outputs.", ic="ban", bad=True)
    step = lambda ok, done: "done" if (ok and done) else ("fail" if not ok else "todo")  # noqa: E731
    case = next((c for c in cases.history() if res and c.id == res["case_id"]), None) if fresh else None
    ui.html_(ui.steps([
        ("Views ready", "done" if ss.ax_views else "todo", " + ".join(v["projection"] for v in ss.ax_views) or "—"),
        ("BiomedCLIP encoder", step(enc.ok, True), "frozen · ready" if enc.ok else "unavailable"),
        ("Pathology classifier", step(chk.ok, True), "verified" if chk.ok else "not verified"),
        ("Study embedding", "done" if case else "todo", f"{case.meta['dim']}-d · {case.meta['encode_s']:.1f}s" if case else ""),
        ("Pathology probabilities", "done" if case else "todo", "14 categories" if case else ""),
        ("Report retrieval", "done" if case and res.get("decision") else "todo",
         ("gated: abstained" if res["decision"]["gated"] < 0 else "gated: report selected") if case and res.get("decision") else ""),
    ]))

    if case is None:
        if live:
            st.caption("Add views and press **Analyse study**. The first run downloads the public encoder weights (~800 MB).")
        st.stop()

    from src.data.schema import LABELS

    probs = {lab: float(case.probs[i]) for i, lab in enumerate(LABELS)}
    if case.meta.get("in_range") is False:
        ui.note(f"<b>Unusual image.</b> This study is further from every library study than 99% of validation studies "
                f"(cosine {case.meta['nearest']:.3f} vs {case.meta['q01']:.3f}). Treat the probabilities as unreliable.", warn=True)
    cl = ui.c_classifier_table(P)
    auroc = dict(zip(cl.label, cl.val_auroc, strict=True))
    ui.plot(charts.probability_bars(probs, active, auroc, c2["tau_pos"], c2["tau_abn"]))
    ui.html_(" ".join([
        f'<span class="rx-chip"><b style="color:{charts.BAND["high"]}">■</b> above τ_abn {c2["tau_abn"]}</span>',
        f'<span class="rx-chip"><b style="color:{charts.BAND["mid"]}">■</b> between</span>',
        f'<span class="rx-chip"><b style="color:{charts.BAND["low"]}">■</b> below τ_pos {c2["tau_pos"]}</span>',
        '<span class="rx-chip"><b style="color:#c9d3e0">■</b> not used by the gate</span>',
    ]))
    st.caption("Model probabilities, not diagnoses. Classifiers were trained with balanced class weights, so values run high "
               "relative to prevalence; read them against the gate thresholds.")
    if st.button("Open retrieval results", type="primary", icon=":material/fact_check:", use_container_width=True):
        cases.open_case(case)
        flows.go("results")
    with st.expander("Processing details"):
        ui.html_(ui.kv([
            ("Encoder", f"<code>{ui.esc(case.meta.get('model_id', enc.model_id)).replace('hf-hub:', '')}</code>"),
            ("Frozen / device", f"{'yes' if case.meta.get('frozen_ok') else 'no'} · {ui.esc(case.meta.get('device'))}"),
            ("Views → study", f"{case.meta['n_views']} → 1 · per-projection mean"),
            ("Study embedding norm", f"{case.meta['study_norm']:.4f}"),
            ("Nearest library study (cosine)", f"{case.meta['nearest']:.3f}" if case.meta.get("nearest") is not None else "n/a"),
            ("Encode time · total", f"{case.meta['encode_s']:.1f}s · {res['total_s']:.1f}s"),
            ("Classifier", f"<code>{(chk.sha256 or '')[:12]}…</code> verified"),
        ]))
        tbl = pd.DataFrame({"Pathology": LABELS, "Probability": [probs[lab] for lab in LABELS],
                            "Val AUROC": [auroc.get(lab) for lab in LABELS], "Used by gate": [lab in active for lab in LABELS]})
        st.dataframe(tbl.sort_values("Probability", ascending=False, na_position="last"), hide_index=True, use_container_width=True,
                     column_config={"Probability": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
                                    "Val AUROC": st.column_config.NumberColumn(format="%.2f")})
