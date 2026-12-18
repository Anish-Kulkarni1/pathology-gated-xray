"""Stage 02: rule-based labeling of all reports, annotation sample + template, MeSH/Problems comparison (train/val)."""

from __future__ import annotations

import json
from dataclasses import asdict

import _common  # noqa: F401
import numpy as np
import pandas as pd

from src.data import access
from src.data.schema import LABELS, NEG, POS, UNC
from src.data.splits import SPLITS
from src.nlp.annotation import build_template, select_annotation_sample
from src.nlp.labeler import RuleBasedLabeler
from src.nlp.mesh_map import cohen_kappa, mesh_matrix
from src.pipeline import cache, load_all_studies, results, save_labels, split_uids, stage_logger
from src.utils.config import Config
from src.utils.io import save_csv, save_json


def _distribution(states: np.ndarray) -> dict[str, list[int]]:
    f = np.nan_to_num(states, nan=-9.0)
    return {"POS": (f == POS).sum(0).tolist(), "NEG": (f == NEG).sum(0).tolist(), "UNC": (f == UNC).sum(0).tolist(), "UNM": np.isnan(states).sum(0).tolist()}


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s02_label")
    labeler = RuleBasedLabeler(window=int(cfg["labeler"]["negation_window"]))
    studies = load_all_studies(cfg).set_index("uid")
    out: dict = {"distribution": {}}
    per_split_states: dict[str, np.ndarray] = {}
    deid_flags = {}
    for split in SPLITS:
        uids = split_uids(cfg, split)
        texts = studies.loc[uids, "report_text"].tolist()
        states, res = labeler.label_many(texts)
        save_labels(cfg, split, uids, states, np.array([r.normal_statement for r in res]))
        per_split_states[split] = states
        trace_path = access.write_path(cfg, "labels", split, "traces.jsonl")
        with open(trace_path, "w", encoding="utf-8") as fh:
            for u, r in zip(uids, res, strict=True):
                fh.write(json.dumps({"uid": u, "traces": [asdict(t) for t in r.traces]}) + "\n")
        if split != "test":  # test label statistics stay sealed until after freezing
            out["distribution"][split] = _distribution(states)
            deid_flags[split] = int(sum(any(t.deid_in_window for t in r.traces) for r in res))
        log.info("Labeled %d %s reports", len(uids), split)

    dist_rows = []
    for split, dist in out["distribution"].items():
        for k, lab in enumerate(LABELS):
            dist_rows.append({"split": split, "label": lab, **{s: dist[s][k] for s in ("POS", "NEG", "UNC", "UNM")}})
    save_csv(pd.DataFrame(dist_rows), results(cfg, "labeler", "label_distribution_trainval.csv"))
    save_json({"reports_with_deid_token_near_a_mention": deid_flags}, results(cfg, "labeler", "deid_near_mentions.json"))

    # Annotation sample (train+val only). Template contains report text -> cache (Drive), gitignored.
    tv_uids = split_uids(cfg, "train") + split_uids(cfg, "val")
    tv_states = np.concatenate([per_split_states["train"], per_split_states["val"]])
    a = cfg["annotation"]
    sample = select_annotation_sample(tv_uids, tv_states, int(a["n_uniform"]), int(a["n_enriched"]), float(cfg["labeler"]["rare_prevalence"]), int(cfg["seed"]))
    template = build_template(sample, studies["report_text"].to_dict())
    tpath = cache(cfg) / "annotations" / "labeler_validation_template.csv"
    tpath.parent.mkdir(parents=True, exist_ok=True)
    if not tpath.exists():
        save_csv(template, tpath)
        log.info("Annotation template written to %s (fill it in and save as labeler_validation_filled.csv)", tpath)
    save_json({"n_S": int((sample["group"] == "S").sum()), "n_E": int((sample["group"] == "E").sum()),
               "frame": "train+val reports", "seed": int(cfg["seed"])}, results(cfg, "labeler", "annotation_sample_design.json"))

    # Secondary comparison with MeSH metadata (train+val only); not ground truth.
    mesh_pos, mesh_normal, unmapped = mesh_matrix(studies.loc[tv_uids, "MeSH"])
    lab_pos = np.nan_to_num(tv_states, nan=-9.0) == POS
    rows = []
    for j, lab in enumerate(LABELS):
        rows.append({"label": lab, "labeler_pos": int(lab_pos[:, j].sum()), "mesh_pos": int(mesh_pos[:, j].sum()),
                     "both_pos": int((lab_pos[:, j] & mesh_pos[:, j]).sum()),
                     "percent_agreement": float((lab_pos[:, j] == mesh_pos[:, j]).mean()),
                     "cohen_kappa": cohen_kappa(lab_pos[:, j], mesh_pos[:, j])})
    save_csv(pd.DataFrame(rows), results(cfg, "labeler", "mesh_agreement_trainval.csv"))
    save_json({"n_reports": len(tv_uids), "mesh_explicit_normal": int(mesh_normal.sum()), "top_unmapped_terms": dict(unmapped.most_common(40)),
               "note": "MeSH/Problems metadata distributed with the Kaggle release; secondary comparison only, absent != negative."},
              results(cfg, "labeler", "mesh_mapping_summary.json"))
    return out


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
