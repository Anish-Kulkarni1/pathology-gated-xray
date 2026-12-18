"""Stage 01: load studies, run integrity checks, build the label-free grouped split and its manifest."""

from __future__ import annotations

import _common  # noqa: F401

from src.data.integrity import check_split_disjoint
from src.data.loader_kaggle import load_studies
from src.data.splits import SPLITS, make_splits
from src.data.text import normalised_for_dedup
from src.pipeline import cache, results, stage_logger, studies_path
from src.utils.config import Config
from src.version import PIPELINE_VERSION
from src.utils.io import environment_info, save_json, save_parquet, sha256_file, sha256_list


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s01_splits")
    p, d = cfg["paths"], cfg["data"]
    root = cfg.get_path("data_root")
    studies, load_stats = load_studies(
        root, p["reports_csv"], p["projections_csv"], p["images_dir"],
        require_images=d["source"] == "kaggle", drop_orphan_images=bool(d.get("drop_orphan_images", True)),
    )
    save_parquet(studies, studies_path(cfg))

    # Split is built from uids only: no label of any kind is read here.
    splits = make_splits(studies["uid"].tolist(), d["split_ratios"], int(cfg["seed"]))
    check_split_disjoint(splits)
    split_dir = cache(cfg) / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        (split_dir / f"{s}_uids.txt").write_text("\n".join(splits[s]))

    # Descriptive hygiene check (train vs val only; train vs test is reported after freezing).
    text = dict(zip(studies["uid"], studies["report_text"].map(normalised_for_dedup), strict=True))
    train_texts = {text[u] for u in splits["train"]}
    dup_val = sum(text[u] in train_texts for u in splits["val"])

    manifest = {
        "code_version": PIPELINE_VERSION,
        "seed": int(cfg["seed"]),
        "split_ratios": d["split_ratios"],
        "split_procedure": "sorted uids, numpy default_rng(seed).permutation, contiguous cut; no labels used",
        "counts": {s: len(splits[s]) for s in SPLITS},
        "uid_list_sha256": {s: sha256_list(splits[s]) for s in SPLITS},
        "source_sha256": {k: sha256_file(root / p[k]) for k in ("reports_csv", "projections_csv")},
        "studies_table_sha256": sha256_file(studies_path(cfg)),
        "load_stats": load_stats,
        "val_reports_with_exact_duplicate_text_in_train": int(dup_val),
        "environment": environment_info(),
    }
    manifest["exclusions"] = {
        "excluded_empty_findings_and_impression": load_stats.get("empty_report_dropped", 0),
        "excluded_no_image_on_disk": load_stats.get("no_image_study_dropped", 0),
        "excluded_orphan_image_rows": load_stats.get("orphan_image_rows_dropped", 0),
        "excluded_listed_images_missing_on_disk": load_stats.get("missing_image_files_dropped", 0),
        "excluded_image_files_not_in_projections_csv": load_stats.get("unlisted_image_files_excluded", 0),
    }
    save_json(manifest, split_dir / "manifest.json")
    save_json(manifest, results(cfg, "manifest_hashes.json"))  # hashes + counts only (no uids)
    log.info("Split counts %s; val exact-duplicate texts in train: %d (templated normals expected)", manifest["counts"], dup_val)
    log.info("Exclusions %s (dataset_summary.md is written by stage 02b)", manifest["exclusions"])
    return manifest


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
