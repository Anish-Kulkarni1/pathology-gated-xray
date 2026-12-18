"""Page 4 — Stress Testing: controlled mismatch injection (C3) and the K / threshold sweep (C4)."""

from __future__ import annotations

import streamlit as st

from radai import MAIN_CONDITIONS, artifacts as art, charts, ui
from radai.paths import get_paths

P = get_paths()
ui.hero("Stress testing · controlled mismatch injection",
        "What happens when retrieval returns the wrong patient's report?",
        "For 0%, 25% and 50% of test studies a deliberately mismatched TRAIN report — one whose definite findings are disjoint "
        "from the reference — is planted at rank 1 of the candidate list. The same studies and the same planted reports are used "
        "for every condition. Injection was never used for training or tuning.")

inj = ui.guarded(ui.c_injection, "Injection results")
if inj is None:
    st.stop()

ui.note("<b>A and B overlap C1 exactly</b> on every chart below (frozen K = 1: a planted rank-1 report is the only candidate they "
        "see, and neither abstains). They are drawn but hidden behind C1.", warn=True)

conds = st.pills("Conditions", MAIN_CONDITIONS, default=["C1", "C2"], selection_mode="multi", key="st_conds") or ["C1"]
r = {row.condition: row for row in inj[inj.rate == 0.5].itertuples()}
c = st.columns(4)
with c[0]:
    ui.card("C1 unsupported @ 50%", f"{r['C1'].halluc_U_study_rate_ans:.3f}",
            f"95% CI [{r['C1'].halluc_U_study_rate_ans_lo:.3f}, {r['C1'].halluc_U_study_rate_ans_hi:.3f}]", "from 0.289 at 0%")
with c[1]:
    ui.card("C2 unsupported @ 50%", f"{r['C2'].halluc_U_study_rate_ans:.3f}",
            f"95% CI [{r['C2'].halluc_U_study_rate_ans_lo:.3f}, {r['C2'].halluc_U_study_rate_ans_hi:.3f}]", "answered studies", accent=True)
with c[2]:
    ui.card("C2 coverage @ 50%", f"{r['C2'].coverage:.3f}", sub="the gate pays for safety with abstention")
with c[3]:
    ui.card("Planted report still returned by C2", f"{r['C2'].injected_report_returned_rate:.1%}",
            sub=f"of injected studies at 50% (C1 returns 100%); rejected {r['C2'].injected_candidate_rejected_rate:.1%}")

tabs = st.tabs(["Hallucination vs injection", "Coverage vs injection", "Coverage–hallucination trade-off", "Validation sweep (C4)", "Data"])
with tabs[0]:
    metric = st.radio("Metric", ["halluc_U_study_rate_ans", "halluc_U_study_rate_all", "halluc_X_study_rate_ans", "micro_f1_14_ans", "micro_f1_14_all"],
                      format_func=lambda k: charts.METRIC_LABELS.get(k, k), horizontal=True, key="st_metric")
    st.plotly_chart(charts.injection_lines(inj, metric, conds), use_container_width=True, config={"displayModeBar": False})
    st.caption("Shaded bands: 95% study-level bootstrap CIs. 'All N' counts an abstention as an empty report.")
with tabs[1]:
    st.plotly_chart(charts.injection_lines(inj, "coverage", conds, ci=False), use_container_width=True, config={"displayModeBar": False})
    st.caption("C2 abstains more as more planted reports reach rank 1, because a rejected candidate is never returned.")
with tabs[2]:
    st.plotly_chart(charts.tradeoff_scatter(inj, conds), use_container_width=True, config={"displayModeBar": False})
    st.caption("Each point is one injection rate (labelled). Down-and-right is better: fewer hallucinations at higher coverage.")
with tabs[3]:
    grid = ui.guarded(ui.c_val_grid, "Validation grid")
    if grid is not None:
        fz = ui.c_frozen(P)
        frozen = {s: v["val"] for s, v in fz["conditions"].items() if "val" in v}
        st.plotly_chart(charts.val_grid_scatter(grid, frozen), use_container_width=True, config={"displayModeBar": False})
        st.caption("Every configuration evaluated on VALIDATION (K ∈ {1,3,5,10,20}, τ_pos, τ_abn, θ quantiles, α). Ringed points are the "
                   "frozen choices. A and B rows with K > 1 sit above C1: on validation, re-ranking with the contradiction score increased "
                   "hallucination, so the pre-registered rule kept K = 1.")
        ui.source(P.results / "tuning" / "val_grid.csv", P.frozen_config)
    try:
        sw = art.posthoc_sweep(P)
        st.markdown("##### How much better could selection be? (post-hoc, descriptive only)")
        c1v = float(inj[(inj.condition == "C1") & (inj.rate == 0)].halluc_U_study_rate_ans.iloc[0])
        st.plotly_chart(charts.oracle_headroom(sw, c1v), use_container_width=True, config={"displayModeBar": False})
        st.caption("oracle@K picks the best of the top-K candidates using TEST reference labels: an unattainable upper bound, computed "
                   "after freezing and never used to choose anything. The frozen run's 'oracle@K' row is K = 1.")
        ui.source(P.results / "test" / "posthoc_sweep_DESCRIPTIVE_ONLY.csv")
    except art.ArtifactMissing as e:
        ui.missing(e, "Post-hoc sweep")
with tabs[4]:
    st.dataframe(inj, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", inj.to_csv(index=False).encode(), "injection.csv", "text/csv")
ui.source(P.results / "test" / "injection.csv")

with st.expander("Injection protocol"):
    st.markdown("""
- A seeded permutation of the test uids selects the first ⌈ρ·N⌉ studies, so the 25% set is contained in the 50% set.
- For each selected study, a TRAIN report is drawn (per-uid seed) among those whose definite-positive set is disjoint from the
  reference's and whose label vector differs from it.
- It is inserted at rank 1 with the original top-1 similarity; the remaining candidates shift down and the list is cut back to K.
- Reference labels are used only to construct the stress test. Injection is applied only at test time.
""")
