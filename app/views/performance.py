"""Performance — the frozen test evaluation, exactly as saved. Nothing is recomputed here."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from radai import CONDITION_NAMES, CONDITIONS, MAIN_CONDITIONS, artifacts as art, charts, components as Cp, ui
from radai.paths import get_paths
from src.utils.compat import zip_strict

P = get_paths()
m = ui.guarded(ui.c_metrics, "Test metrics")
if m is None:
    st.stop()
fz = ui.c_frozen(P)
try:
    ts = str(art.run_record(P)["runs"][-1]["timestamp"])[:10]
except (art.ArtifactMissing, KeyError, IndexError):
    ts = "—"
sha, ok = art.frozen_sha_matches(P)
Cp.title("Research performance",
         f"Saved results of the frozen experiment on the held-out test set ({m['n_test']} studies, evaluated once on {ts}). "
         "These are not live measurements of the current session.", kicker="Performance")
ui.html_(f'<div class="rd-legend" style="margin:-.6rem 0 1.2rem 0">{Cp.pill("Saved experiment results", "neutral")} '
         f'{Cp.pill("frozen build " + sha[:10] + (" · verified" if ok else " · MISMATCH"), "ok" if ok else "bad")} '
         "<span>95% study-level bootstrap confidence intervals · naive = top-1 retrieval, gated = pathology hard gate</span></div>")

long, paired = art.conditions_long(m), art.paired_long(m)
C, D = m["conditions"], m["paired_differences"]["C2-C1"]


def cid(d: dict) -> tuple[float, float]:
    return d["ci_low"], d["ci_high"]


k = st.columns(4)
specs = [("Unsupported findings", "halluc_U_study_rate_ans", True, "alert"), ("Clinical precision", "micro_p_14_ans", False, "target"),
         ("Clinical recall", "micro_r_14_ans", False, "search"), ("Clinical F1 (micro)", "micro_f1_14_ans", False, "layers")]
for col, (lab, key, lower, ic) in zip_strict(k, specs):
    with col:
        foot = (f"vs naive {ui.delta(D[key]['diff'], lower, cid(D[key]))}" if key in D
                else "no paired difference saved")
        ui.kpi(lab, f"{C['C2'][key]['value']:.3f}",
               ci=f"{ui.fmt_ci(C['C2'][key])} · naive {C['C1'][key]['value']:.3f}", foot=foot, ic=ic, accent=key == "halluc_U_study_rate_ans")
st.caption(f"Large values are gated retrieval on answered studies. Coverage: gated {C['C2']['coverage']['value']:.1%} "
           f"({ui.fmt_ci(C['C2']['coverage'])}) vs naive {C['C1']['coverage']['value']:.1%}; the gate abstains on "
           f"{C['C2']['abstention_rate']['value']:.1%} of studies. Source: results/{P.run}/test/metrics.json")

with st.expander("What these metrics mean"):
    st.markdown("""
| Metric | Definition |
|---|---|
| **Clinical precision / recall / F1** | Positive findings in the returned report vs the reference report, labelled by the rule-based labeler; micro-averaged over 14 CheXpert labels |
| **Unsupported findings** | Share of answered studies whose returned report states at least one finding the reference does not (negated or not mentioned) — the hallucination rate |
| **Explicit contradictions** | Stricter: the reference explicitly negates the finding |
| **Coverage / abstention** | Share of studies that receive a report / are left without one |
| **BLEU-4, ROUGE-L** | Word overlap with the reference — lexical, not clinical, correctness |

Because reports are returned verbatim, "copied" hallucinations equal unsupported findings by construction. Full definitions: `reports/metrics_definitions.md`.
""")
st.write("")
tabs = st.tabs(["Naive vs gated", "Mismatch stress test", "All conditions", "Per pathology", "Tuning", "Configuration & data"])

with tabs[0]:
    a, b = st.columns([1.35, 1], gap="medium")
    with a, ui.card("p_cmp"):
        ui.section("Naive vs pathology-gated", "Answered studies · dots are point estimates, whiskers 95% CIs", "split")
        ui.plot(charts.naive_vs_gated(long, ["halluc_U_study_rate_ans", "halluc_X_study_rate_ans", "micro_f1_14_ans",
                                             "macro_f1_14_ans", "coverage", "rouge_l_ans"]))
    with b, ui.card("p_forest"):
        ui.section("Paired differences", "Gated − naive on the same studies; a CI crossing 0 means no evidence of change", "chart")
        ui.plot(charts.forest(paired, "C2-C1", ["halluc_U_study_rate_ans", "halluc_U_study_rate_all", "halluc_X_study_rate_ans",
                                                "micro_f1_14_ans", "micro_f1_14_all", "macro_f1_14_ans", "coverage", "rouge_l_ans"]))
    ui.note(f"The gate's reduction in unsupported findings comes mainly from abstaining on {C['C2']['abstention_rate']['value']:.1%} "
            f"of studies. Counting abstentions as empty reports, micro-F1 is {C['C1']['micro_f1_14_all']['value']:.3f} (naive) vs "
            f"{C['C2']['micro_f1_14_all']['value']:.3f} (gated). Validation selected K = 1, so the contradiction-score and rerank "
            "alternatives return the naive report by construction.")

with tabs[1]:
    inj = ui.guarded(ui.c_injection, "Injection results")
    if inj is not None:
        r = {row.condition: row for row in inj[inj.rate == 0.5].itertuples()}
        k2 = st.columns(4)
        with k2[0]:
            ui.kpi("Unsupported @ 50% · naive", f"{r['C1'].halluc_U_study_rate_ans:.3f}",
                   ci=f"95% CI [{r['C1'].halluc_U_study_rate_ans_lo:.3f}, {r['C1'].halluc_U_study_rate_ans_hi:.3f}]", ic="search")
        with k2[1]:
            ui.kpi("Unsupported @ 50% · gated", f"{r['C2'].halluc_U_study_rate_ans:.3f}",
                   ci=f"95% CI [{r['C2'].halluc_U_study_rate_ans_lo:.3f}, {r['C2'].halluc_U_study_rate_ans_hi:.3f}]", ic="shield", accent=True)
        with k2[2]:
            g, n = r["C2"], int(r["C2"].n_corrupted)
            q = inj[(inj.rate == 0.25) & (inj.condition == "C2")]
            q25 = f" · at 25%: {q.injected_candidate_rejected_rate.iloc[0]:.1%}" if len(q) else ""
            ui.kpi("Planted reports rejected @ 50%", f"{g.injected_candidate_rejected_rate:.1%}",
                   ci=f"{round(g.injected_candidate_rejected_rate * n)} of {n} planted rank-1 reports; "
                      f"{g.injected_report_returned_rate:.1%} were returned{q25}", ic="ban")
        with k2[3]:
            ui.kpi("Coverage @ 50% · gated", f"{r['C2'].coverage:.1%}", ci="the cost of rejecting", ic="gauge")
        st.write("")
        a, b = st.columns([1.3, 1], gap="medium")
        with a, ui.card("p_inj"):
            ui.section("Hallucination as mismatches are injected", "A wrong report is planted at rank 1 for 0 / 25 / 50% of studies", "zap")
            metric = st.segmented_control("Metric", ["halluc_U_study_rate_ans", "halluc_X_study_rate_ans", "halluc_U_study_rate_all",
                                                     "micro_f1_14_ans"], default="halluc_U_study_rate_ans",
                                          format_func=lambda x: {"halluc_U_study_rate_ans": "Unsupported", "halluc_X_study_rate_ans": "Contradictions",
                                                                 "halluc_U_study_rate_all": "Unsupported (all N)", "micro_f1_14_ans": "Micro-F1"}[x],
                                          key="pf_metric") or "halluc_U_study_rate_ans"
            ui.plot(charts.injection_lines(inj, metric, ["C1", "C2"]))
        with b, ui.card("p_trade"):
            ui.section("Coverage vs hallucination", "Each point is one injection rate", "gauge")
            ui.plot(charts.tradeoff_scatter(inj, ["C1", "C2"]))
        with st.expander("Injection protocol and data"):
            st.markdown("- A seeded permutation of the test studies selects the first ⌈ρ·N⌉; the 25% set is inside the 50% set.\n"
                        "- Each selected study gets a TRAIN report whose definite findings are disjoint from its reference, placed at rank 1.\n"
                        "- The same studies and planted reports are used for every condition. Injection was never used for training or tuning.")
            ui.table(inj, wide=True)
        ui.source(P.results / "test" / "injection.csv")

with tabs[2]:
    with ui.card("p_all"):
        a, b = st.columns([1, 2.3], gap="medium")
        with a:
            view = st.segmented_control("Denominator", ["Answered", "All studies"], default="Answered", key="pf_view") or "Answered"
            opts = (["halluc_U_study_rate_ans", "halluc_X_study_rate_ans", "halluc_strict_study_rate_ans", "micro_p_14_ans",
                     "micro_r_14_ans", "micro_f1_14_ans",
                     "macro_f1_14_ans", "coverage", "bleu4_ans", "rouge_l_ans"] if view == "Answered"
                    else ["halluc_U_study_rate_all", "micro_f1_14_all", "macro_f1_14_all", "coverage"])
            metric = st.selectbox("Metric", opts, format_func=lambda x: charts.METRIC_LABELS.get(x, x), key="pf_m2")
            conds = st.pills("Conditions", CONDITIONS, default=CONDITIONS, selection_mode="multi", key="pf_conds")
            st.caption(" · ".join(CONDITION_NAMES[c] for c in CONDITIONS))
        with b:
            if conds:
                ui.plot(charts.condition_bars(long, metric, conds))
            st.caption("B3 and oracle@K use test reference labels (upper bounds). BLEU / ROUGE-L measure wording overlap, not clinical "
                       "correctness. Published R2Gen IU X-Ray scores (BLEU-4 0.165, ROUGE-L 0.371) use a different split and setup and "
                       "are not comparable.")
        tm = ["coverage", "halluc_U_study_rate_ans", "halluc_X_study_rate_ans", "micro_p_14_ans", "micro_r_14_ans",
              "micro_f1_14_ans", "macro_f1_14_ans",
              "micro_f1_14_all", "bleu4_ans", "rouge_l_ans"]
        t = long[long.metric.isin(tm)].copy()
        t["cell"] = t.apply(lambda r: f"{r.value:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if pd.notna(r.lo) else f"{r.value:.3f}", axis=1)
        wide = t.pivot(index="condition", columns="metric", values="cell").reindex(CONDITIONS)[tm]
        wide.columns = [charts.METRIC_LABELS.get(x, x) for x in wide.columns]
        with st.expander("Table with 95% CIs"):
            ui.table(wide.rename_axis("Condition"), index=True, wide=True)
            st.download_button("Download CSV", wide.to_csv().encode(), "rad_ai_results.csv", "text/csv")

with tabs[3]:
    a, b = st.columns([1.4, 1], gap="medium")
    with a, ui.card("p_pl"):
        ui.section("Clinical F1 per pathology", "Answered studies · * fewer than 10 test positives", "layers")
        try:
            pl = art.per_label(P, MAIN_CONDITIONS)
            dist = art.label_distribution_test(P)
            rare = set(dist.loc[dist.rare_flag.astype(bool), "label"])
            ui.plot(charts.per_label_f1(pl, ["C1", "C2"], rare))
        except art.ArtifactMissing as e:
            ui.missing(e, "Per-label results")
    with b, ui.card("p_auc"):
        ui.section("Classifier quality", "Validation AUROC · teal labels are used by the gate", "gauge")
        cl = ui.guarded(ui.c_classifier_table, "Classifier summary")
        if cl is not None:
            ui.plot(charts.auroc_bars(cl, 0.65))

with tabs[4]:
    a, b = st.columns([1.3, 1], gap="medium")
    with a, ui.card("p_grid"):
        ui.section("Validation search", "Every configuration tried before freezing; ringed points were frozen", "sliders")
        grid = ui.guarded(ui.c_val_grid, "Validation grid")
        if grid is not None:
            ui.plot(charts.val_grid_scatter(grid, {s: v["val"] for s, v in fz["conditions"].items() if "val" in v}))
    with b, ui.card("p_oracle"):
        ui.section("Selection headroom", "Post-hoc and descriptive only: best-of-K using test labels", "target")
        try:
            sw = art.posthoc_sweep(P)
            inj2 = ui.c_injection(P)
            c1v = float(inj2[(inj2.condition == "C1") & (inj2.rate == 0)].halluc_U_study_rate_ans.iloc[0])
            ui.plot(charts.oracle_headroom(sw, c1v))
            st.caption("An unattainable upper bound computed after freezing; it shows that better candidates usually exist within the top few.")
        except art.ArtifactMissing as e:
            ui.missing(e, "Post-hoc sweep")

with tabs[5]:
    s = ui.guarded(ui.c_summary, "Dataset summary")
    if s:
        a, b = st.columns([1, 1.4], gap="medium")
        with a, ui.card("p_ds"):
            ui.section("IU X-Ray (Kaggle release)", "Split by study; all views of a study stay together", "database")
            ex, sc = s["exclusions"], s["split_counts"]
            ui.html_(ui.kv([("Usable studies", f"{s['usable_studies']:,}"), ("Image views", f"{s['usable_images']:,}"),
                            ("Train · validation · test", f"{sc['train']:,} · {sc['val']} · {sc['test']}"),
                            ("Excluded empty reports", f"{ex['excluded_empty_findings_and_impression']}"),
                            ("Excluded unlisted image files", f"{ex['excluded_image_files_not_in_projections_csv']}"),
                            ("Patient identifier", "not available")]))
        with b, ui.card("p_vs"):
            ui.section("View structure", "Studies per split by available projections", "image")
            vs = pd.DataFrame(s["view_structure_by_split"]).T
            vs.columns = [c.replace("_", " ") for c in vs.columns]
            ui.table(vs.rename_axis("Split"), index=True, digits=0)
        ui.source(P.results / "dataset_summary.json")
    with ui.card("p_cfg"):
        ui.section("Frozen experiment configuration", "Selected on validation before the single test run", "lock")
        fp = m["frozen_params"]
        ui.html_(ui.kv([("Retrieval design", ui.esc(fz["retrieval"]["design"].replace("_", " "))),
                        ("Naive (C1)", f"top-1, K = {fp['C1']['k']}"),
                        ("Gate (C2)", f"K = {fp['C2']['k']} · τ_pos = {fp['C2']['tau_pos']} · τ_abn = {fp['C2']['tau_abn']}"),
                        ("Gate-active labels", ui.esc(", ".join(fz["active_labels"]))),
                        ("Configuration hash", f"<code>{sha[:16]}…</code>")]))
