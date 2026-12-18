"""Stage 07: the single TEST run with the frozen configuration.

Runs B1, B2, B3 (oracle, test-only upper bound), oracle@K, C1, C2, A and B on the same test studies,
C3 mismatch injection at the configured rates, paired study-level bootstrap comparisons, a post-hoc
(descriptive only) threshold sweep, train-vs-test hygiene checks and the MeSH metadata robustness check.
Refuses to run without a valid frozen config, and refuses a second run unless --allow-rerun is given
(which is then recorded).
"""

from __future__ import annotations

import datetime as dt
import itertools

import _common  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from src.data import access
from src.data.schema import LABELS, NEG, POS, UNC
from src.data.text import normalised_for_dedup
from src.evaluation.bootstrap import bootstrap_metrics, bootstrap_weights, paired_difference, point_metrics
from src.evaluation.metrics import per_label_table, per_study_stats
from src.nlp.mesh_map import mesh_matrix
from src.pipeline import (held_out_uids, build_library, fixed_outputs, load_embeddings, load_labels, load_model, load_split_studies, model_path,
                          private_dir, results, selection_outputs, split_uids, stage_logger)
from src.retrieval.baselines import constant_normal_index, oracle_at_k, oracle_indices, random_indices
from src.retrieval.injection import inject
from src.retrieval.retriever import Retriever
from src.retrieval.strategies import select
from src.utils.config import Config
from src.utils.io import environment_info, load_json, save_csv, save_json, save_npy, sha256_file

STAGE = access.TEST_STAGE
DIFF_KEYS = ["halluc_U_study_rate_ans", "halluc_U_study_rate_all", "halluc_X_study_rate_ans", "halluc_strict_study_rate_ans",
             "halluc_U_finding_rate", "halluc_X_finding_rate", "micro_f1_14_ans", "micro_f1_14_all", "macro_f1_14_ans",
             "coverage", "bleu4_ans", "rouge_l_ans"]
INJ_KEYS = ["halluc_U_study_rate_ans", "halluc_U_study_rate_all", "halluc_X_study_rate_ans", "micro_f1_14_ans", "micro_f1_14_all", "coverage"]


def main(cfg: Config, allow_rerun: bool = False) -> dict:
    log = stage_logger(cfg, "s07_test")
    frozen_sha = access.verify_frozen(cfg)
    frozen = yaml.safe_load(access.frozen_paths(cfg)[0].read_text())
    record_path = results(cfg, "test", "RUN_RECORD.json")
    previous = []
    if record_path.exists():
        if not allow_rerun:
            raise PermissionError(f"Test already run ({record_path}). Use --allow-rerun only for a documented reason; it will be recorded.")
        previous = load_json(record_path).get("runs", [])
    if sha256_file(model_path(cfg)) != frozen["hashes"]["classifier"]:
        raise RuntimeError("Classifier file differs from the one recorded in the frozen config.")

    seed = int(cfg["seed"])
    g, ev = frozen["gating"], cfg["evaluation"]
    lib = build_library(cfg, STAGE)
    uids, ref_states = load_labels(cfg, "test", STAGE)
    _, q_img, _ = load_embeddings(cfg, "test", STAGE)
    test_studies = load_split_studies(cfg, "test", STAGE)
    ref_text = test_studies["report_text"].tolist()
    model = load_model(cfg)
    probs = model.predict_proba(q_img)
    save_npy(probs, access.write_path(cfg, "probs", "test", "probs.npy"))
    active = np.array([lab in frozen["active_labels"] for lab in LABELS])
    weights = np.array([frozen["reliability_weights"][lab] for lab in LABELS])
    retr = Retriever(lib, frozen["retrieval"]["design"], fused_lambda=frozen["retrieval"]["fused_lambda"] or 0.5, train_uids=split_uids(cfg, "train"), held_out_uids=held_out_uids(cfg))
    save_json(retr.audit(), results(cfg, "retrieval", "library_audit_test.json"))
    k_max = int(frozen["k_max"])
    cand_idx, cand_sims = retr.topk(q_img, k_max)
    cand_states = lib.states[cand_idx]
    n = len(uids)
    W = bootstrap_weights(n, int(ev["bootstrap_reps"]), seed)
    level = float(ev["ci"])
    params = {name: c["params"] for name, c in frozen["conditions"].items()}

    def run(strategy, states, sims, idx):
        sel = select(strategy, params[strategy], states, sims, probs, active, weights, g["unc_weight"], g["normal_weight"], g["zscore_eps"])
        return sel, selection_outputs(lib, idx, sel.choice)

    outputs: dict[str, tuple] = {}
    b1 = constant_normal_index(lib.report_text, lib.states)
    outputs["B1"] = (*fixed_outputs(lib, np.full(n, b1)), np.full(n, b1))
    b2 = random_indices(n, len(lib.uids), seed, uids)
    outputs["B2"] = (*fixed_outputs(lib, b2), b2)
    b3 = oracle_indices(ref_states, lib.states, retr.similarity_matrix(q_img))
    outputs["B3"] = (*fixed_outputs(lib, b3), b3)
    k_or = int(params["C2"]["k"])
    choice_or = oracle_at_k(ref_states, cand_states[:, :k_or])
    outputs["oracle@K"] = selection_outputs(lib, cand_idx, choice_or)
    selections = {}
    for strat in ("C1", "C2", "A", "B"):
        sel, out = run(strat, cand_states, cand_sims, cand_idx)
        selections[strat] = sel
        outputs[strat] = out

    stats, metrics, per_label = {}, {}, {}
    for name, (o_states, o_text, answered, lib_idx) in outputs.items():
        stats[name] = per_study_stats(o_states, ref_states, answered, o_text, ref_text)
        metrics[name] = bootstrap_metrics(stats[name], W, level)
        per_label[name] = per_label_table(stats[name])
        save_csv(per_label[name], results(cfg, "test", "per_label", f"{name.replace('@', '_at_')}.csv"))
        priv = pd.DataFrame({"uid": uids, "answered": answered, "chosen_library_uid": [lib.uids[j] if j >= 0 else "" for j in lib_idx],
                             "n_out_pos": stats[name]["n_out_pos"], "n_U": stats[name]["n_U"], "n_X": stats[name]["n_X"], "n_Q": stats[name]["n_Q"]})
        save_csv(priv, private_dir(cfg) / f"test_per_study_{name.replace('@', '_at_')}.csv")
    diffs = {f"{a}-C1": paired_difference(stats[a], stats["C1"], W, DIFF_KEYS, level) for a in ("C2", "A", "B")}
    gate_info = {"C2_rule1_rejection_rate_of_candidates": float(selections["C2"].extra["rule1_rejections"].mean()),
                 "C2_rule2_rejection_rate_of_candidates": float(selections["C2"].extra["rule2_rejections"].mean())}

    # C3: mismatch injection.
    inj_rows = []
    for rate in cfg["injection"]["rates"]:
        n_idx, n_sims, mask, injected = inject(cand_idx, cand_sims, uids, ref_states, lib.states, float(rate), seed)
        n_states = lib.states[n_idx]
        for strat in ("C1", "C2", "A", "B"):
            sel, (o_states, o_text, answered, lib_idx) = run(strat, n_states, n_sims, n_idx)
            st = per_study_stats(o_states, ref_states, answered, o_text, ref_text, lexical=False)
            bm = bootstrap_metrics(st, W, level)
            row = {"rate": float(rate), "condition": strat, "n_corrupted": int(mask.sum())}
            for k in INJ_KEYS:
                row[k], row[f"{k}_lo"], row[f"{k}_hi"] = bm[k]["value"], bm[k]["ci_low"], bm[k]["ci_high"]
            row["injected_report_returned_rate"] = float((lib_idx[mask] == injected[mask]).mean()) if mask.any() else float("nan")
            if strat == "C2" and mask.any():
                row["injected_candidate_rejected_rate"] = float(sel.extra["rejected"][mask, 0].mean())
            inj_rows.append(row)
    inj = pd.DataFrame(inj_rows)
    save_csv(inj, results(cfg, "test", "injection.csv"))

    # Post-hoc sweep on test: DESCRIPTIVE ONLY, never used for selection.
    t = cfg["tuning"]
    sweep = []
    for k, tp, ta in itertools.product(t["k_grid"], t["tau_pos_grid"], t["tau_abn_grid"]):
        sel = select("C2", {"k": k, "tau_pos": tp, "tau_abn": ta}, cand_states, cand_sims, probs, active, weights, g["unc_weight"], g["normal_weight"], g["zscore_eps"])
        o = selection_outputs(lib, cand_idx, sel.choice)
        m = point_metrics(per_study_stats(o[0], ref_states, o[2], o[1], ref_text, lexical=False))
        sweep.append({"strategy": "C2", "k": k, "tau_pos": tp, "tau_abn": ta, **{kk: m[kk] for kk in DIFF_KEYS if not kk.startswith(("bleu", "rouge"))}})
    for k in t["k_grid"]:
        for a in t["alpha_grid"]:
            sel = select("B", {"k": k, "alpha": a}, cand_states, cand_sims, probs, active, weights, g["unc_weight"], g["normal_weight"], g["zscore_eps"])
            o = selection_outputs(lib, cand_idx, sel.choice)
            m = point_metrics(per_study_stats(o[0], ref_states, o[2], o[1], ref_text, lexical=False))
            sweep.append({"strategy": "B", "k": k, "alpha": a, **{kk: m[kk] for kk in DIFF_KEYS if not kk.startswith(("bleu", "rouge"))}})
        o = selection_outputs(lib, cand_idx, oracle_at_k(ref_states, cand_states[:, :k]))
        m = point_metrics(per_study_stats(o[0], ref_states, o[2], o[1], ref_text, lexical=False))
        sweep.append({"strategy": "oracle@K", "k": k, **{kk: m[kk] for kk in DIFF_KEYS if not kk.startswith(("bleu", "rouge"))}})
    save_csv(pd.DataFrame(sweep), results(cfg, "test", "posthoc_sweep_DESCRIPTIVE_ONLY.csv"))

    # Hygiene checks (train vs test), descriptive.
    train_texts = set(map(normalised_for_dedup, lib.report_text))
    hygiene = {"test_reports_with_exact_duplicate_text_in_train": int(sum(normalised_for_dedup(x) in train_texts for x in ref_text)),
               "test_studies_with_near_duplicate_train_image": int(((q_img @ lib.image_emb.T).max(axis=1) > float(cfg["data"]["near_duplicate_cosine"])).sum()),
               "near_duplicate_threshold": float(cfg["data"]["near_duplicate_cosine"])}

    # Test label distribution & rare labels (now allowed).
    f = np.nan_to_num(ref_states, nan=-9.0)
    dist = pd.DataFrame({"label": LABELS, "POS": (f == POS).sum(0), "NEG": (f == NEG).sum(0), "UNC": (f == UNC).sum(0), "UNM": np.isnan(ref_states).sum(0)})
    dist["rare_flag"] = dist["POS"] < int(ev["rare_label_min_support"])
    save_csv(dist, results(cfg, "test", "label_distribution_test.csv"))

    # MeSH metadata robustness: reference side replaced by metadata POS (absent -> UNM). Secondary only.
    mesh_pos, _, _ = mesh_matrix(test_studies["MeSH"])
    mesh_ref = np.where(mesh_pos, POS, np.nan)
    mesh_stats = {name: per_study_stats(outputs[name][0], mesh_ref, outputs[name][2], outputs[name][1], ref_text, lexical=False) for name in ("C1", "C2", "A", "B")}
    mesh_check = {name: {k: bootstrap_metrics(s, W, level)[k] for k in ("halluc_U_study_rate_ans", "halluc_U_finding_rate", "micro_f1_14_ans")} for name, s in mesh_stats.items()}
    mesh_check["C2-C1"] = paired_difference(mesh_stats["C2"], mesh_stats["C1"], W, ["halluc_U_study_rate_ans", "halluc_U_finding_rate"], level)
    mesh_check["note"] = "Reference labels from MeSH metadata (absent treated as not-positive); secondary robustness check, not ground truth."

    out = {"n_test": n, "frozen_sha256": frozen_sha, "conditions": metrics, "paired_differences": diffs, "gate_info": gate_info,
           "hygiene": hygiene, "mesh_metadata_check": mesh_check, "frozen_params": params,
           "notes": {"copied_subset": "For verbatim retrieval output, copied hallucinations == unsupported findings by construction.",
                     "B3_oracle": "B3 and oracle@K select reports using TEST REFERENCE LABELS: upper bounds, not achievable.",
                     "lexical": "BLEU/ROUGE-L are lexical-overlap metrics, not clinical correctness metrics."}}
    save_json(out, results(cfg, "test", "metrics.json"))
    runs = list(previous) + [{"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "frozen_sha256": frozen_sha, "rerun": bool(previous)}]
    save_json({"runs": runs, "environment": environment_info()}, record_path)
    log.info("TEST run complete (n=%d). C1 vs C2 unsupported study rate: %.3f vs %.3f", n,
             metrics["C1"]["halluc_U_study_rate_ans"]["value"], metrics["C2"]["halluc_U_study_rate_ans"]["value"])
    return out


if __name__ == "__main__":
    args = _common.parse_args(__doc__, lambda p: p.add_argument("--allow-rerun", action="store_true"))
    main(_common.setup(args), args.allow_rerun)
