"""Dataset summary built from the outputs that stages 00-02 already wrote (no re-splitting, no re-labeling).

Inputs and where each stage writes them (``<cache>`` = paths.cache_dir, ``<results>`` = paths.results_dir):

* stage 00: ``<results>/dataset_inspection.json`` (+ ``<reports>/dataset_inspection.md``)
* stage 01: ``<cache>/data/studies.parquet``, ``<cache>/splits/{train,val,test}_uids.txt``,
  ``<cache>/splits/manifest.json`` (+ ``<results>/manifest_hashes.json``)
* stage 02: ``<cache>/labels/{train,val}_labels.parquet``, ``<cache>/sealed/labels/test_labels.parquet``,
  ``<cache>/annotations/labeler_validation_template.csv``, ``<results>/labeler/*``

Output: ``<reports>/dataset_summary.md`` and ``<results>/dataset_summary.json`` (aggregate counts only).
Test labels are never opened: only the existence of the sealed file and the test *uid list* are used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data import access
from src.data.splits import SPLITS
from src.utils.config import Config
from src.utils.io import load_json, save_json, sha256_file


class StaleArtifactError(RuntimeError):
    """An input exists but was written by an older code version and lacks required fields."""


def expected_paths(cfg: Config) -> dict[str, Path]:
    cache, res, rep = cfg.get_path("cache_dir"), cfg.get_path("results_dir"), cfg.get_path("reports_dir")
    return {
        "inspection_json": res / "dataset_inspection.json",
        "inspection_md": rep / "dataset_inspection.md",
        "studies_table": cache / "data" / "studies.parquet",
        "manifest": cache / "splits" / "manifest.json",
        **{f"{s}_uids": cache / "splits" / f"{s}_uids.txt" for s in SPLITS},
        "train_labels": access.artifact_path(cfg, "labels", "train", "labels.parquet"),
        "val_labels": access.artifact_path(cfg, "labels", "val", "labels.parquet"),
        "test_labels_sealed": access.artifact_path(cfg, "labels", "test", "labels.parquet"),
        "annotation_template": cache / "annotations" / "labeler_validation_template.csv",
        "summary_md": rep / "dataset_summary.md",
        "summary_json": res / "dataset_summary.json",
    }


def prep_outputs_current(cfg: Config) -> tuple[bool, list[str]]:
    """True if stage 01-02 outputs exist and were built from the CSVs currently on disk.

    Lets the notebook skip re-splitting and re-labeling. The split is a pure function of the uid list
    and the seed, so it only needs rebuilding when the source CSVs or the seed change.
    """
    p, reasons = expected_paths(cfg), []
    for key in ("studies_table", "manifest", "train_uids", "val_uids", "test_uids", "train_labels", "val_labels",
                "test_labels_sealed", "annotation_template"):
        if not p[key].exists():
            reasons.append(f"missing {key}: {p[key]}")
    if p["manifest"].exists():
        m = load_json(p["manifest"])
        root = cfg.get_path("data_root")
        for key in ("reports_csv", "projections_csv"):
            src = root / cfg["paths"][key]
            if not src.exists():
                reasons.append(f"source CSV not found: {src}")
            elif m.get("source_sha256", {}).get(key) != sha256_file(src):
                reasons.append(f"{key} changed since the split was built")
        if int(m.get("seed", -1)) != int(cfg["seed"]):
            reasons.append("seed differs from the split manifest")
    return not reasons, reasons


def _view_structure(projections: pd.Series) -> dict[str, int]:
    proj = projections.map(lambda ps: [str(x).strip().lower() for x in ps])
    has = proj.map(set)
    return {
        "studies": int(len(proj)),
        "images": int(proj.map(len).sum()),
        "frontal_and_lateral": int(has.map(lambda x: {"frontal", "lateral"} <= x).sum()),
        "frontal_only": int(has.map(lambda x: x == {"frontal"}).sum()),
        "lateral_only": int(has.map(lambda x: x == {"lateral"}).sum()),
        "repeated_same_projection": int(proj.map(lambda ps: len(ps) != len(set(ps))).sum()),
    }


def build_dataset_summary(cfg: Config) -> dict[str, Any]:
    """Compute the summary, cross-check every source against the others, and return it (aggregate only)."""
    p = expected_paths(cfg)
    missing = [k for k in ("inspection_json", "studies_table", "manifest", "train_uids", "val_uids", "test_uids") if not p[k].exists()]
    if missing:
        raise FileNotFoundError("dataset summary needs: " + ", ".join(f"{k} ({p[k]})" for k in missing))

    insp, man = load_json(p["inspection_json"]), load_json(p["manifest"])
    if "unlisted_image_files" not in insp or "study_exclusions" not in insp:
        raise StaleArtifactError(f"{p['inspection_json']} was written by older code (no unlisted-file list / exclusions); rerun stage 00.")
    ls = man["load_stats"]
    splits = {s: [u for u in p[f"{s}_uids"].read_text().split() if u] for s in SPLITS}
    studies = pd.read_parquet(p["studies_table"], columns=["uid", "projections"]).set_index("uid")

    ex = insp["study_exclusions"]
    checks = {
        "usable_studies: inspection == loader": ex["usable_studies"] == ls["n_studies"],
        "empty reports: inspection == loader": ex["excluded_empty_findings_and_impression"] == ls["empty_report_dropped"],
        "unlisted files: count == listed names": insp.get("n_disk_images_not_listed", 0) == len(insp["unlisted_image_files"]),
        "split counts sum to usable studies": sum(len(v) for v in splits.values()) == ls["n_studies"],
        "split counts match manifest": {s: len(v) for s, v in splits.items()} == man["counts"],
        "splits are disjoint": len(set().union(*splits.values())) == sum(len(v) for v in splits.values()),
        "studies table matches split uids": set(studies.index) == set().union(*splits.values()),
        "unlisted files not used by any study": True,
    }
    unlisted_names = [r["filename"] for r in insp["unlisted_image_files"]]
    if unlisted_names:
        used = set(pd.read_parquet(p["studies_table"], columns=["filenames"])["filenames"].explode())
        checks["unlisted files not used by any study"] = not (set(unlisted_names) & used)

    by_split = {s: _view_structure(studies.loc[splits[s], "projections"]) for s in SPLITS}
    checks["images per split sum to loaded views"] = sum(v["images"] for v in by_split.values()) == ls["n_views"]

    template: dict[str, Any] = {"path": str(p["annotation_template"]), "exists": p["annotation_template"].exists()}
    if template["exists"]:
        t = pd.read_csv(p["annotation_template"], dtype={"uid": str}, usecols=["uid", "group"])
        template.update(rows=int(len(t)), groups={k: int(v) for k, v in t["group"].value_counts().items()},
                        test_uids_in_template=len(set(t["uid"]) & set(splits["test"])))
        checks["annotation template has no test studies"] = template["test_uids_in_template"] == 0

    sealing = {
        "train_labels_present": p["train_labels"].exists(),
        "val_labels_present": p["val_labels"].exists(),
        "test_labels_in_sealed_cache": p["test_labels_sealed"].exists(),
        "test_labels_outside_sealed_cache": access.artifact_path(cfg, "labels", "train", "x").parent.joinpath("test_labels.parquet").exists(),
    }
    checks["test labels only in sealed cache"] = not sealing["test_labels_outside_sealed_cache"]

    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"dataset summary consistency checks failed: {failed}")

    return {
        "source": cfg["data"]["source"],
        "manifest_code_version": man.get("code_version", "pre-0.4 (no version recorded)"),
        "seed": man["seed"],
        "exclusions": {
            "raw_report_rows": ls["n_report_rows"],
            "raw_image_rows": ls["n_image_rows"],
            "excluded_empty_findings_and_impression": ls["empty_report_dropped"],
            "excluded_no_image_on_disk": ls["no_image_study_dropped"],
            "excluded_orphan_image_rows": ls["orphan_image_rows_dropped"],
            "excluded_listed_images_missing_on_disk": ls["missing_image_files_dropped"],
            "excluded_image_files_not_in_projections_csv": len(unlisted_names),
            "image_rows_of_excluded_studies": ex["image_rows_of_excluded_studies"],
        },
        "unlisted_image_files": insp["unlisted_image_files"],
        "usable_studies": ls["n_studies"],
        "usable_images": ls["n_views"],
        "split_counts": {s: len(v) for s, v in splits.items()},
        "view_structure_by_split": by_split,
        "val_reports_with_exact_duplicate_text_in_train": man.get("val_reports_with_exact_duplicate_text_in_train"),
        "patient_id_column_present": insp["patient_id_column_present"],
        "identifier_like_columns": insp["identifier_like_columns"],
        "annotation_template": template,
        "sealing": sealing,
        "consistency_checks": checks,
    }


def summary_markdown(s: dict[str, Any]) -> str:
    ex, c = s["exclusions"], s["split_counts"]
    src = "SYNTHETIC smoke data" if s["source"] == "synthetic" else "Kaggle IU X-Ray release"
    lines = ["# Dataset summary", "",
             f"_Generated by `experiments/s02b_dataset_summary.py` from the stage 00-02 outputs ({src}). Aggregate counts only._", "",
             "## Exclusions", "",
             f"- report rows in the CSV: {ex['raw_report_rows']}; image rows in the projections CSV: {ex['raw_image_rows']}",
             f"- **excluded studies, findings AND impression both empty: {ex['excluded_empty_findings_and_impression']}** "
             f"(their {ex['image_rows_of_excluded_studies']} image rows are dropped with them)",
             f"- excluded studies, no image present on disk: {ex['excluded_no_image_on_disk']}",
             f"- excluded image rows, uid not in reports CSV: {ex['excluded_orphan_image_rows']}; listed but missing on disk: {ex['excluded_listed_images_missing_on_disk']}",
             f"- **excluded image files on disk but not in the projections CSV: {ex['excluded_image_files_not_in_projections_csv']}**",
             f"- **usable: {s['usable_studies']} studies, {s['usable_images']} images**", ""]
    if s["unlisted_image_files"]:
        lines += ["### Unlisted image files (excluded)", "",
                  "| filename | uid from name | uid in reports CSV | listed images for that uid | byte-identical to |", "|---|---|---|---|---|"]
        for r in s["unlisted_image_files"]:
            lines.append(f"| `{r['filename']}` | {r['uid_from_filename']} | {r['uid_in_reports_csv']} | "
                         f"{r['listed_images_for_that_uid']} | {', '.join(r['byte_identical_to_listed']) or 'none'} |")
        lines += ["", "The projections CSV is the only record of a file's study and projection, so these files have no valid study mapping.", ""]
    lines += [f"## Split (by study uid, seed {s['seed']}, no labels used)", "",
              "| split | studies | images | frontal+lateral | frontal only | lateral only | repeated projection |", "|---|---|---|---|---|---|---|"]
    for name in ("train", "val", "test"):
        v = s["view_structure_by_split"][name]
        lines.append(f"| {name} | {c[name]} | {v['images']} | {v['frontal_and_lateral']} | {v['frontal_only']} | {v['lateral_only']} | {v['repeated_same_projection']} |")
    lines += ["", "## Image aggregation", "",
              "All views of a study stay in the study's split and form one study embedding: L2-normalise each view, average the views "
              "within each projection, re-normalise each projection, average the available frontal and lateral representations, "
              "re-normalise. A single-projection study uses that projection alone. (`src/vision/aggregate_views.py`)", "",
              "## Patient identifiers (limitation)", "",
              f"Identifier-like columns: `{s['identifier_like_columns']}`; patient-ID column present: **{s['patient_id_column_present']}**. "
              "Splits are grouped by study uid. The collection is described as one study per patient, which cannot be verified from these "
              "files (reports/limitations.md section 5).", "",
              f"- val reports whose exact normalised text also occurs in train: {s['val_reports_with_exact_duplicate_text_in_train']} "
              "(templated normal reports; not evidence of shared patients)", "",
              "## Labeling outputs", ""]
    t = s["annotation_template"]
    if t["exists"]:
        lines.append(f"- annotation template: {t['rows']} reports, groups {t['groups']}, test studies included: {t['test_uids_in_template']} "
                     "(stored on Drive only; contains report text)")
    else:
        lines.append("- annotation template: **not found** (run stage 02)")
    sl = s["sealing"]
    lines += [f"- train / val labels present: {sl['train_labels_present']} / {sl['val_labels_present']}",
              f"- test labels in sealed cache: {sl['test_labels_in_sealed_cache']}; outside it: {sl['test_labels_outside_sealed_cache']}", "",
              "## Consistency checks", ""] + [f"- {'PASS' if ok else 'FAIL'}: {k}" for k, ok in s["consistency_checks"].items()]
    return "\n".join(lines) + "\n"


def write_dataset_summary(cfg: Config) -> dict[str, Path]:
    s = build_dataset_summary(cfg)
    p = expected_paths(cfg)
    p["summary_md"].parent.mkdir(parents=True, exist_ok=True)
    p["summary_md"].write_text(summary_markdown(s), encoding="utf-8")
    public = {k: v for k, v in s.items() if k != "annotation_template"} | {
        "annotation_template": {k: v for k, v in s["annotation_template"].items() if k != "path"}}
    save_json(public, p["summary_json"])
    return {"summary_md": p["summary_md"], "summary_json": p["summary_json"]}
