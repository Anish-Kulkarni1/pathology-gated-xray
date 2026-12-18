"""Page 1 — Research Dashboard: the frozen test results, exactly as saved."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from radai import CONDITION_NAMES, CONDITIONS, MAIN_CONDITIONS, artifacts as art, charts, ui
from radai.paths import get_paths

P = get_paths()
ui.hero("Research dashboard · IU X-Ray · frozen test evaluation",
        "Does pathology gating reduce retrieval-induced hallucinations?",
        "Frozen BiomedCLIP image embeddings retrieve a historical TRAIN report; logistic-regression pathology "
        "probabilities decide whether to keep it, re-rank it or abstain. Every number on this page is read from the "
        "saved result files of the single test run; nothing is recomputed or estimated here.")

m = ui.guarded(ui.c_metrics, "Test metrics")
summary = ui.guarded(ui.c_summary, "Dataset summary")
if m is None:
    st.stop()

long = art.conditions_long(m)
paired = art.paired_long(m)
C = m["conditions"]
d21 = m["paired_differences"]["C2-C1"]

# --- headline cards ------------------------------------------------------------------------------
c = st.columns(5)
with c[0]:
    ui.card("Test studies", f"{m['n_test']}", sub="identical set in every condition")
with c[1]:
    ui.card("Unsupported · C1", f"{C['C1']['halluc_U_study_rate_ans']['value']:.3f}", ui.fmt_ci(C["C1"]["halluc_U_study_rate_ans"]),
            "studies with ≥1 finding absent from the reference")
with c[2]:
    ui.card("Unsupported · C2", f"{C['C2']['halluc_U_study_rate_ans']['value']:.3f}", ui.fmt_ci(C["C2"]["halluc_U_study_rate_ans"]),
            f"Δ vs C1 <b>{d21['halluc_U_study_rate_ans']['diff']:+.3f}</b> "
            f"[{d21['halluc_U_study_rate_ans']['ci_low']:+.3f}, {d21['halluc_U_study_rate_ans']['ci_high']:+.3f}]", accent=True)
with c[3]:
    ui.card("Coverage · C2", f"{C['C2']['coverage']['value']:.3f}", ui.fmt_ci(C["C2"]["coverage"]),
            f"abstains on {C['C2']['abstention_rate']['value']:.1%} of studies")
with c[4]:
    ui.card("Micro-F1 · C2", f"{C['C2']['micro_f1_14_ans']['value']:.3f}", ui.fmt_ci(C["C2"]["micro_f1_14_ans"]),
            sub=f"C1 {C['C1']['micro_f1_14_ans']['value']:.3f}; all-N view {C['C1']['micro_f1_14_all']['value']:.3f} → {C['C2']['micro_f1_14_all']['value']:.3f}")
ui.source(P.results / "test" / "metrics.json")

ui.note("<b>Reading the result.</b> The hard gate (C2) lowers the unsupported-finding rate on the studies it answers, "
        "and its paired 95% CI excludes zero, but it does so mainly by <b>abstaining</b> on 14% of studies. "
        "With abstentions counted as empty reports, micro-F1 is unchanged (Δ "
        f"{m['paired_differences']['C2-C1']['micro_f1_14_all']['diff']:+.3f}, CI includes 0) and ROUGE-L falls. "
        "<b>A, B and oracle@K are identical to C1 by construction</b>: validation selected K = 1 for every condition, so they had "
        "a single candidate to choose from (see the post-run audit, <code>reports/postrun_audit.md</code>).", warn=True)

tabs = st.tabs(["Main comparison", "Paired differences", "Per-label", "Lexical overlap", "Dataset", "Classifier"])

# --- main comparison -----------------------------------------------------------------------------
with tabs[0]:
    left, right = st.columns([1, 2.2])
    with left:
        view = st.radio("Denominator", ["Answered studies", "All studies (abstention = empty report)"], key="dash_view")
        opts = (["halluc_U_study_rate_ans", "halluc_X_study_rate_ans", "halluc_strict_study_rate_ans", "halluc_U_finding_rate",
                 "micro_f1_14_ans", "macro_f1_14_ans", "coverage"] if view.startswith("Answered")
                else ["halluc_U_study_rate_all", "micro_f1_14_all", "macro_f1_14_all", "coverage"])
        metric = st.selectbox("Metric", opts, format_func=lambda k: charts.METRIC_LABELS.get(k, k), key="dash_metric")
        conds = st.pills("Conditions", CONDITIONS, default=CONDITIONS, selection_mode="multi", key="dash_conds")
        st.caption(" · ".join(CONDITION_NAMES[c] for c in CONDITIONS))
        st.caption(("Lower is better." if metric in charts.LOWER_IS_BETTER else "Higher is better.")
                   + " Whiskers: 95% study-level bootstrap CIs. B3 and oracle@K use test reference labels (upper bounds).")
    with right:
        if conds:
            st.plotly_chart(charts.condition_bars(long, metric, conds), use_container_width=True, config={"displayModeBar": False})
    tbl_metrics = ["coverage", "halluc_U_study_rate_ans", "halluc_X_study_rate_ans", "halluc_strict_study_rate_ans",
                   "halluc_U_study_rate_all", "micro_f1_14_ans", "macro_f1_14_ans", "micro_f1_14_all", "bleu4_ans", "rouge_l_ans"]
    t = long[long.metric.isin(tbl_metrics)].copy()
    t["cell"] = t.apply(lambda r: f"{r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if pd.notna(r.lo) else f"{r.value:.3f}", axis=1)
    wide = t.pivot(index="condition", columns="metric", values="cell").reindex(CONDITIONS)[tbl_metrics]
    wide.columns = [charts.METRIC_LABELS.get(x, x) for x in wide.columns]
    with st.expander("Full table with 95% CIs", expanded=False):
        st.dataframe(wide, use_container_width=True)
        st.download_button("Download CSV", wide.to_csv().encode(), "rad_ai_main_comparison.csv", "text/csv")
    st.caption("Copied hallucinations equal unsupported findings by construction (the generator returns the retrieved report verbatim), "
               "so they are not shown as separate evidence.")

# --- paired differences ----------------------------------------------------------------------------
with tabs[1]:
    comp = st.radio("Comparison", list(m["paired_differences"]), horizontal=True, key="dash_comp")
    fm = ["halluc_U_study_rate_ans", "halluc_U_study_rate_all", "halluc_X_study_rate_ans", "halluc_strict_study_rate_ans",
          "halluc_U_finding_rate", "micro_f1_14_ans", "micro_f1_14_all", "macro_f1_14_ans", "coverage", "bleu4_ans", "rouge_l_ans"]
    st.plotly_chart(charts.forest(paired, comp, fm), use_container_width=True, config={"displayModeBar": False})
    if comp in ("A-C1", "B-C1"):
        ui.note(f"<b>{comp}: every difference is exactly zero.</b> The frozen {comp[0]} configuration uses K = 1, so it returns the same "
                "report as C1 for all 574 test studies. This is an identity configuration chosen on validation, not evidence that the "
                "method has no effect at larger K.")
    mesh = m.get("mesh_metadata_check", {})
    if mesh:
        try:
            mc = mesh["C2"]["halluc_U_study_rate_ans"]["value"] - mesh["C1"]["halluc_U_study_rate_ans"]["value"]
            st.caption(f"Robustness: re-scoring the reference side with the Kaggle MeSH/Problems metadata gives C2 − C1 unsupported "
                       f"rate {mc:+.3f} (secondary metadata, not ground truth).")
        except (KeyError, TypeError):
            pass
    ui.source(P.results / "test" / "metrics.json")

# --- per label -------------------------------------------------------------------------------------
with tabs[2]:
    try:
        pl = art.per_label(P, MAIN_CONDITIONS)
        dist = art.label_distribution_test(P)
        rare = set(dist.loc[dist.rare_flag.astype(bool), "label"])
        sel = st.pills("Conditions", MAIN_CONDITIONS, default=["C1", "C2"], selection_mode="multi", key="pl_conds")
        st.plotly_chart(charts.per_label_f1(pl, sel or ["C1"], rare), use_container_width=True, config={"displayModeBar": False})
        st.caption("\\* fewer than 10 reference positives in test: F1 for these labels is unstable. Per-label CIs are not computed.")
        with st.expander("Test label distribution (reference report, labeler states)"):
            st.dataframe(dist, use_container_width=True, hide_index=True)
        ui.source(P.results / "test" / "per_label", P.results / "test" / "label_distribution_test.csv")
    except art.ArtifactMissing as e:
        ui.missing(e, "Per-label results")

# --- lexical ---------------------------------------------------------------------------------------
with tabs[3]:
    ui.note("<b>BLEU and ROUGE-L measure lexical overlap, not clinical correctness.</b> A templated normal report (B1) scores well on "
            "them while saying nothing about the image. 142 test reports have an exact duplicate text in the train library, which "
            "inflates lexical scores for every retrieval condition alike.")
    lex = ["bleu1_ans", "bleu2_ans", "bleu3_ans", "bleu4_ans", "rouge_l_ans"]
    metric_l = st.selectbox("Metric", lex, index=3, format_func=lambda k: charts.METRIC_LABELS[k], key="lex_metric")
    st.plotly_chart(charts.condition_bars(long, metric_l, CONDITIONS), use_container_width=True, config={"displayModeBar": False})
    r2 = [("BLEU-1", 0.470), ("BLEU-2", 0.304), ("BLEU-3", 0.219), ("BLEU-4", 0.165), ("METEOR", 0.187), ("ROUGE-L", 0.371)]
    with st.expander("Published R2Gen (Chen et al., EMNLP 2020) on IU X-Ray — context only, not comparable"):
        st.dataframe(pd.DataFrame(r2, columns=["metric", "R2Gen (published)"]), hide_index=True)
        st.caption("Different splits, preprocessing, tokenisation and test configuration: these numbers cannot be compared with ours "
                   "and no claim of better or worse performance is made.")
    ui.source(P.results / "test" / "metrics.json")

# --- dataset ---------------------------------------------------------------------------------------
with tabs[4]:
    if summary:
        ex = summary["exclusions"]
        cols = st.columns(4)
        with cols[0]:
            ui.card("Usable studies", f"{summary['usable_studies']:,}", sub=f"from {ex['raw_report_rows']:,} report rows")
        with cols[1]:
            ui.card("Usable images", f"{summary['usable_images']:,}", sub=f"from {ex['raw_image_rows']:,} image rows")
        with cols[2]:
            sc = summary["split_counts"]
            ui.card("Train / Val / Test", f"{sc['train']:,} / {sc['val']} / {sc['test']}", sub="seeded random split by study uid")
        with cols[3]:
            ui.card("Excluded", f"{ex['excluded_empty_findings_and_impression']} reports · {ex['excluded_image_files_not_in_projections_csv']} images",
                    sub="empty findings+impression · image files with no projection record")
        vs = pd.DataFrame(summary["view_structure_by_split"]).T
        st.markdown("##### View structure per split")
        st.dataframe(vs.rename(columns=lambda x: x.replace("_", " ")), use_container_width=True)
        st.caption("Each study is embedded as one vector: views are L2-normalised, averaged within each projection, re-normalised, "
                   "averaged across the available projections and re-normalised. Views of a study never enter different splits.")
        ui.note("<b>No patient identifier</b> is available in the Kaggle release, so the split is by study uid. The collection is "
                "described as one study per patient, but that cannot be verified from these files.", warn=True)
        checks = summary.get("consistency_checks", {})
        st.markdown(" ".join(ui.badge(("✓ " if v else "✗ ") + k, "ok" if v else "bad") for k, v in checks.items()), unsafe_allow_html=True)
        ui.source(P.results / "dataset_summary.json")

# --- classifier ------------------------------------------------------------------------------------
with tabs[5]:
    cl = ui.guarded(ui.c_classifier_table, "Classifier summary")
    if cl is not None:
        fz = ui.c_frozen(P)
        st.plotly_chart(charts.auroc_bars(cl, 0.65), use_container_width=True, config={"displayModeBar": False})
        st.caption(f"Logistic regression on frozen 512-d BiomedCLIP study embeddings; masked targets (definite POS/NEG only). "
                   f"Labels with val AUROC ≥ 0.65 and enough support are gate-active: {', '.join(fz['active_labels'])}.")
        with st.expander("Per-label support, C and validation metrics"):
            cols = ["label", "status", "C", "val_auroc", "val_ap", "gate_active", "train_pos", "train_neg", "train_unc", "train_unm", "val_pos", "val_neg"]
            st.dataframe(cl[cols], use_container_width=True, hide_index=True)
        ui.source(P.results / "classifier" / "per_label.csv", P.frozen_config)
