"""Stage 06: C4 grid on VAL (K, gate thresholds, theta, alpha), pre-registered selection rule, then FREEZE.

Selection rule (fixed before looking at results):
  C2 and A: lowest val study-level unsupported-finding rate (answered) subject to
            coverage >= tuning.min_coverage and micro-F1(14, answered) >= C1 micro-F1 - tuning.max_f1_drop.
            Fallback 1: highest coverage among configs that reduce the unsupported rate vs C1.
            Fallback 2: highest coverage overall (documented as "no config reduced hallucination").
  B:        highest val micro-F1 (14, answered); ties -> lower unsupported rate.
The frozen configuration is written with a sha256 sidecar; the test stage refuses to run without it.
"""

from __future__ import annotations

import itertools

import _common  # noqa: F401
import numpy as np
import pandas as pd
import yaml

from src.data import access
from src.data.schema import LABELS
from src.evaluation.bootstrap import point_metrics
from src.evaluation.metrics import per_study_stats
from src.pipeline import held_out_uids, build_library, cache, load_embeddings, load_labels, load_model, load_split_studies, model_path, results, selection_outputs, split_uids, stage_logger
from src.retrieval.gating import contradiction_score
from src.retrieval.retriever import Retriever
from src.retrieval.strategies import select
from src.utils.config import Config
from src.utils.io import load_json, save_csv, save_json, sha256_file

STAGE = "tune"
KEYS = ["coverage", "micro_f1_14_ans", "macro_f1_14_ans", "halluc_U_study_rate_ans", "halluc_X_study_rate_ans",
        "halluc_U_finding_rate", "halluc_strict_study_rate_ans", "micro_f1_14_all"]


def _choose(df: pd.DataFrame, c1: dict, min_cov: float, max_drop: float) -> tuple[pd.Series, str]:
    feasible = df[(df["coverage"] >= min_cov) & (df["micro_f1_14_ans"] >= c1["micro_f1_14_ans"] - max_drop)]
    if len(feasible):
        best = feasible.sort_values(["halluc_U_study_rate_ans", "coverage", "micro_f1_14_ans"], ascending=[True, False, False]).iloc[0]
        return best, "primary rule"
    reducing = df[df["halluc_U_study_rate_ans"] < c1["halluc_U_study_rate_ans"]]
    if len(reducing):
        return reducing.sort_values(["coverage", "halluc_U_study_rate_ans"], ascending=[False, True]).iloc[0], "fallback 1: no config met coverage/F1 constraints"
    return df.sort_values(["coverage", "micro_f1_14_ans"], ascending=False).iloc[0], "fallback 2: no config reduced hallucination vs C1"


def main(cfg: Config, force: bool = False) -> dict:
    log = stage_logger(cfg, "s06_tune")
    frozen_path, sha_path = access.frozen_paths(cfg)
    if frozen_path.exists() and not force:
        raise FileExistsError(f"{frozen_path} already exists. Re-tuning after freezing is refused (use --force only before any test run).")
    if force and cfg["data"]["source"] != "synthetic" and (cfg.get_path("results_dir") / "test" / "RUN_RECORD.json").exists():
        raise PermissionError("A test run has already been recorded; re-tuning would invalidate it.")

    t, g = cfg["tuning"], cfg["gating"]
    lib = build_library(cfg, STAGE)
    _, ref_states = load_labels(cfg, "val", STAGE)
    _, q_img, _ = load_embeddings(cfg, "val", STAGE)
    ref_text = load_split_studies(cfg, "val", STAGE)["report_text"].tolist()
    probs = np.load(access.read_path(cfg, "probs", "val", "probs.npy", STAGE))
    model = load_model(cfg)
    min_auroc = float(cfg["classifier"]["min_val_auroc"])
    active, weights = model.active_mask(min_auroc), model.reliability_weights()
    design = load_json(cache(cfg) / "tuning" / "retrieval_design.json")
    retr = Retriever(lib, design["design"], fused_lambda=design["fused_lambda"] or 0.5, train_uids=split_uids(cfg, "train"), held_out_uids=held_out_uids(cfg))
    save_json(retr.audit(), results(cfg, "retrieval", "library_audit_tune.json"))
    k_max = max(t["k_grid"])
    cand_idx, cand_sims = retr.topk(q_img, k_max)
    cand_states = lib.states[cand_idx]

    def evaluate(strategy: str, params: dict) -> dict:
        sel = select(strategy, params, cand_states, cand_sims, probs, active, weights, float(g["unc_weight"]), float(g["normal_weight"]), float(g["zscore_eps"]))
        out_states, out_text, answered, _ = selection_outputs(lib, cand_idx, sel.choice)
        m = point_metrics(per_study_stats(out_states, ref_states, answered, out_text, ref_text, lexical=False))
        return {"strategy": strategy, **params, **{k: m[k] for k in KEYS}}

    c1 = evaluate("C1", {"k": 1})
    rows = [c1]
    for k, tp, ta in itertools.product(t["k_grid"], t["tau_pos_grid"], t["tau_abn_grid"]):
        rows.append(evaluate("C2", {"k": k, "tau_pos": tp, "tau_abn": ta}))
    for k in t["k_grid"]:
        min_s = contradiction_score(cand_states[:, :k], probs, active, weights, float(g["unc_weight"]), float(g["normal_weight"])).min(axis=1)
        for q in t["theta_quantiles"]:
            rows.append(evaluate("A", {"k": k, "theta": float(np.quantile(min_s, q)), "theta_quantile": q}))
        for a in t["alpha_grid"]:
            rows.append(evaluate("B", {"k": k, "alpha": a}))
    grid = pd.DataFrame(rows)
    save_csv(grid, results(cfg, "tuning", "val_grid.csv"))

    chosen: dict = {}
    for strat in ("C2", "A"):
        best, rule = _choose(grid[grid["strategy"] == strat], c1, float(t["min_coverage"]), float(t["max_f1_drop"]))
        params = {"k": int(best["k"])}
        params.update({"tau_pos": float(best["tau_pos"]), "tau_abn": float(best["tau_abn"])} if strat == "C2" else {"theta": float(best["theta"]), "theta_quantile": float(best["theta_quantile"])})
        chosen[strat] = {"params": params, "selection": rule, "val": {k: float(best[k]) for k in KEYS}}
    bgrid = grid[grid["strategy"] == "B"].sort_values(["micro_f1_14_ans", "halluc_U_study_rate_ans"], ascending=[False, True])
    bb = bgrid.iloc[0]
    chosen["B"] = {"params": {"k": int(bb["k"]), "alpha": float(bb["alpha"])}, "selection": "max val micro-F1", "val": {k: float(bb[k]) for k in KEYS}}
    chosen["C1"] = {"params": {"k": 1}, "selection": "fixed", "val": {k: float(c1[k]) for k in KEYS}}

    frozen = {
        "frozen_from": cfg["_config_file"],
        "run_name": cfg["run_name"],
        "seed": int(cfg["seed"]),
        "retrieval": design,
        "k_max": int(k_max),
        "active_labels": [lab for lab, a in zip(LABELS, active, strict=True) if a],
        "reliability_weights": {lab: float(w) for lab, w in zip(LABELS, weights, strict=True)},
        "gating": {"unc_weight": float(g["unc_weight"]), "normal_weight": float(g["normal_weight"]), "zscore_eps": float(g["zscore_eps"])},
        "conditions": chosen,
        "selection_rule": __doc__.strip().splitlines()[2:9],
        "hashes": {"classifier": sha256_file(model_path(cfg)), "split_manifest": sha256_file(cache(cfg) / "splits" / "manifest.json")},
    }
    frozen_path.parent.mkdir(parents=True, exist_ok=True)
    frozen_path.write_text(yaml.safe_dump(frozen, sort_keys=False), encoding="utf-8")
    sha_path.write_text(sha256_file(frozen_path))
    save_json(frozen, results(cfg, "tuning", "frozen_config_snapshot.json"))
    log.info("FROZEN configuration written to %s (sha256 %s)", frozen_path, sha_path.read_text()[:12])
    for s, v in chosen.items():
        log.info("  %s: %s (%s)", s, v["params"], v["selection"])
    return frozen


if __name__ == "__main__":
    args = _common.parse_args(__doc__, lambda p: p.add_argument("--force", action="store_true", help="overwrite an existing frozen config (only before any test run)"))
    main(_common.setup(args), args.force)
