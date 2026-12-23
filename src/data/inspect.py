"""Raw dataset inspection. Produces aggregate counts only; never labels, never report text."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.integrity import investigate_unlisted_images
from src.data.loader_kaggle import read_raw_tables
from src.data.text import DEID_PATTERN, canonical_report

ID_LIKE_HINTS = ("id", "patient", "subject", "mrn", "study", "accession", "uid")


def _describe_lengths(s: pd.Series) -> dict[str, float]:
    if s.empty:
        return {}
    q = np.percentile(s, [0, 25, 50, 75, 95, 100])
    return {"min": float(q[0]), "p25": float(q[1]), "median": float(q[2]), "p75": float(q[3]), "p95": float(q[4]), "max": float(q[5]), "mean": float(s.mean())}


def _mesh_terms(series: pd.Series) -> Counter:
    terms: Counter = Counter()
    for value in series.fillna(""):
        for part in str(value).split(";"):
            major = part.split("/")[0].strip().lower()
            if major:
                terms[major] += 1
    return terms


def inspect_dataset(data_root: Path, reports_csv: str, projections_csv: str, images_dir: str, check_images: bool = True) -> dict[str, Any]:
    reports, proj = read_raw_tables(data_root, reports_csv, projections_csv)
    out: dict[str, Any] = {
        "reports_columns": list(reports.columns),
        "projections_columns": list(proj.columns),
        "n_report_rows": int(len(reports)),
        "n_unique_report_uids": int(reports["uid"].nunique()),
        "n_image_rows": int(len(proj)),
        "n_unique_image_uids": int(proj["uid"].nunique()),
        "n_duplicate_filenames": int(proj["filename"].duplicated().sum()),
        "projection_counts": {str(k): int(v) for k, v in proj["projection"].value_counts(dropna=False).items()},
        "uids_reports_only": int(len(set(reports["uid"]) - set(proj["uid"]))),
        "uids_images_only": int(len(set(proj["uid"]) - set(reports["uid"]))),
    }
    per_uid = proj.groupby("uid").size()
    out["images_per_uid"] = {str(k): int(v) for k, v in per_uid.value_counts().sort_index().items()}
    view_sets = proj.groupby("uid")["projection"].apply(lambda s: "+".join(sorted(s.astype(str))))
    out["view_combinations"] = {k: int(v) for k, v in view_sets.value_counts().head(10).items()}

    # Identifier-like columns that actually exist (patient-ID availability is documented from this).
    out["identifier_like_columns"] = sorted({c for c in list(reports.columns) + list(proj.columns) if any(h in c.lower() for h in ID_LIKE_HINTS)})
    out["patient_id_column_present"] = any("patient" in c.lower() or "subject" in c.lower() or "mrn" in c.lower() for c in out["identifier_like_columns"])

    for field in ("findings", "impression", "indication", "comparison", "MeSH", "Problems"):
        if field in reports.columns:
            out[f"empty_{field}"] = int(reports[field].isna().sum() + (reports[field].astype(str).str.strip() == "").sum())
    text = [canonical_report(f, i) for f, i in zip(reports["findings"], reports["impression"], strict=True)]
    text_s = pd.Series(text)
    out["empty_findings_and_impression"] = int((text_s.str.len() == 0).sum())
    out["report_word_length"] = _describe_lengths(text_s[text_s.str.len() > 0].str.split().map(len))

    deid = text_s.map(lambda t: len(DEID_PATTERN.findall(t)))
    out["deid"] = {
        "reports_with_XXXX": int((deid > 0).sum()),
        "fraction_reports_with_XXXX": float((deid > 0).mean()) if len(deid) else 0.0,
        "total_XXXX_tokens": int(deid.sum()),
        "mean_XXXX_per_report": float(deid.mean()) if len(deid) else 0.0,
    }
    for field in ("findings", "impression"):
        if field in reports.columns:
            out["deid"][f"reports_with_XXXX_in_{field}"] = int(reports[field].fillna("").astype(str).str.contains(DEID_PATTERN).sum())

    for col in ("MeSH", "Problems"):
        if col in reports.columns:
            vals = reports[col].fillna("").astype(str)
            out[f"{col}_summary"] = {
                "n_normal_exact": int((vals.str.strip().str.lower() == "normal").sum()),
                "n_multi_term": int(vals.str.contains(";").sum()),
                "has_qualifiers_slash": int(vals.str.contains("/").sum()),
                "top_major_terms": dict(_mesh_terms(vals).most_common(40)),
                "n_distinct_major_terms": int(len(_mesh_terms(vals))),
            }

    norm_text = text_s.str.lower().str.replace(r"[^a-z0-9 ]", " ", regex=True).str.split().str.join(" ")
    out["n_exact_duplicate_report_texts"] = int(norm_text[norm_text.str.len() > 0].duplicated().sum())

    if check_images:
        img_dir = data_root / images_dir
        out["images_dir_exists"] = img_dir.is_dir()
        if img_dir.is_dir():
            on_disk = {p.name for p in img_dir.iterdir() if p.is_file()}
            out["n_image_files_on_disk"] = len(on_disk)
            out["n_listed_images_missing_on_disk"] = int((~proj["filename"].isin(on_disk)).sum())
            out["n_disk_images_not_listed"] = len(on_disk - set(proj["filename"]))
            out["unlisted_image_files"] = investigate_unlisted_images(img_dir, proj, set(reports["uid"]))

    out["images_checked"] = bool(check_images)
    out.setdefault("unlisted_image_files", [])  # empty when images were not checked (synthetic smoke data)
    out.setdefault("n_disk_images_not_listed", 0)

    # Study-level exclusions the loader will apply (same rules as src/data/loader_kaggle.load_studies).
    text_by_uid = dict(zip(reports["uid"], text, strict=True))
    present = proj
    if check_images and out.get("images_dir_exists"):
        present = proj[proj["filename"].isin(on_disk)]
    with_image = set(present["uid"])
    empty_uids = {u for u, t in text_by_uid.items() if len(t) == 0}
    no_image_uids = {u for u in text_by_uid if u not in with_image} - empty_uids
    out["study_exclusions"] = {
        "raw_report_rows": int(len(reports)),
        "excluded_empty_findings_and_impression": len(empty_uids),
        "excluded_no_listed_image_on_disk": len(no_image_uids),
        "usable_studies": int(len(reports) - len(empty_uids) - len(no_image_uids)),
        "excluded_image_files_not_in_projections_csv": int(out.get("n_disk_images_not_listed", 0)),
        "image_rows_of_excluded_studies": int(proj["uid"].isin(empty_uids | no_image_uids).sum()),
    }
    usable = proj[~proj["uid"].isin(empty_uids | no_image_uids)]
    combos = usable.groupby("uid")["projection"].apply(lambda s: "+".join(sorted(s.astype(str))))
    has = usable.groupby("uid")["projection"].agg(lambda s: frozenset(s.astype(str)))
    out["usable_view_structure"] = {
        "frontal_and_lateral": int(has.map(lambda x: {"Frontal", "Lateral"} <= x).sum()),
        "frontal_only": int(has.map(lambda x: x == {"Frontal"}).sum()),
        "lateral_only": int(has.map(lambda x: x == {"Lateral"}).sum()),
        "single_image": int((usable.groupby("uid").size() == 1).sum()),
        "repeated_same_projection": int(usable.groupby(["uid", "projection"]).size().gt(1).groupby(level=0).any().sum()),
        "view_combinations": {k: int(v) for k, v in combos.value_counts().items()},
    }
    return out


def inspection_markdown(info: dict[str, Any], source_note: str) -> str:
    lines = ["# Dataset inspection", "", f"_Generated automatically by `experiments/s00_inspect_dataset.py`. Source: {source_note}._", ""]
    lines += ["All numbers below are computed from the files on disk. No labels are used at this stage.", ""]
    lines += ["## Tables", "", f"- reports columns: `{info['reports_columns']}`", f"- projections columns: `{info['projections_columns']}`",
              f"- report rows: **{info['n_report_rows']}** (unique uids: {info['n_unique_report_uids']})",
              f"- image rows: **{info['n_image_rows']}** (unique uids: {info['n_unique_image_uids']})",
              f"- duplicated filenames: {info['n_duplicate_filenames']}",
              f"- uids only in reports CSV: {info['uids_reports_only']}; only in projections CSV: {info['uids_images_only']}", ""]
    lines += ["## Identifiers and patient-level grouping", "",
              f"- identifier-like columns present: `{info['identifier_like_columns']}`",
              f"- patient-ID column present: **{info['patient_id_column_present']}**", "",
              "The collection paper (Demner-Fushman et al., JAMIA 2016) reports 3,996 reports and refers to 3,996 patients in its abstract, "
              "and R2Gen (Chen et al., 2020, Table 1) lists equal patient and report counts for IU X-Ray, i.e. the collection is "
              "described as one study per patient (the exact full-text wording could not be checked: paywalled). The Kaggle release does not "
              "expose a patient identifier, so this cannot be verified from the files. Splits are grouped by `uid` (one study). "
              "Residual risk is small and unverifiable; duplicate-text and near-duplicate-image counts are reported descriptively.", ""]
    lines += ["## Views", "", f"- projection counts: `{info['projection_counts']}`", f"- images per uid: `{info['images_per_uid']}`",
              f"- most common view combinations: `{info['view_combinations']}`", ""]
    lines += ["## Report text", ""]
    for k in [k for k in info if k.startswith("empty_")]:
        lines.append(f"- {k}: {info[k]}")
    lines += [f"- report word length: `{info['report_word_length']}`",
              f"- exact duplicate normalised report texts (templated normals expected): {info['n_exact_duplicate_report_texts']}", ""]
    lines += ["## De-identification tokens (`XXXX`)", "", "Kept in canonical text; masked as `[DEID]` only inside the NLP labeler.", ""]
    lines += [f"- {k}: {v}" for k, v in info["deid"].items()] + [""]
    for col in ("MeSH", "Problems"):
        if f"{col}_summary" in info:
            s = info[f"{col}_summary"]
            lines += [f"## `{col}` metadata", "", f"- exactly 'normal': {s['n_normal_exact']}", f"- multi-term rows: {s['n_multi_term']}",
                      f"- rows with '/' qualifiers: {s['has_qualifiers_slash']}", f"- distinct major terms: {s['n_distinct_major_terms']}",
                      f"- top major terms: `{s['top_major_terms']}`", "",
                      "Provenance: treated as metadata distributed with the Kaggle release; not used as ground truth (see reports/limitations.md).", ""]
    if "images_dir_exists" in info:
        lines += ["## Image files", "", f"- images dir exists: {info['images_dir_exists']}"]
        for k in ("n_image_files_on_disk", "n_listed_images_missing_on_disk", "n_disk_images_not_listed"):
            if k in info:
                lines.append(f"- {k}: {info[k]}")
    if info.get("unlisted_image_files"):
        lines += ["", "### Image files on disk but not in the projections CSV", "",
                  "| filename | uid from name | uid in reports | listed images for uid | byte-identical to | decision |", "|---|---|---|---|---|---|"]
        for r in info["unlisted_image_files"]:
            lines.append(f"| `{r['filename']}` | {r['uid_from_filename']} | {r['uid_in_reports_csv']} | {r['listed_images_for_that_uid']} | "
                         f"{', '.join(r['byte_identical_to_listed']) or 'none'} | {r['decision']} |")
        lines += ["", "No valid study mapping: the projections CSV is the only source of the uid-projection link, so these files are excluded."]
    ex = info.get("study_exclusions")
    if ex:
        lines += ["", "## Study exclusions (applied by the loader)", "",
                  f"- raw report rows: {ex['raw_report_rows']}",
                  f"- excluded, findings AND impression empty: **{ex['excluded_empty_findings_and_impression']}**",
                  f"- excluded, no listed image present on disk: {ex['excluded_no_listed_image_on_disk']}",
                  f"- image rows belonging to excluded studies: {ex['image_rows_of_excluded_studies']}",
                  f"- image files excluded because not in the projections CSV: {ex['excluded_image_files_not_in_projections_csv']}",
                  f"- **usable studies: {ex['usable_studies']}**"]
    vs = info.get("usable_view_structure")
    if vs:
        lines += ["", "## View structure of usable studies", "",
                  f"- frontal + lateral: {vs['frontal_and_lateral']}", f"- frontal only: {vs['frontal_only']}",
                  f"- lateral only: {vs['lateral_only']}", f"- single image: {vs['single_image']}",
                  f"- with a repeated projection (e.g. two frontals): {vs['repeated_same_projection']}",
                  f"- all view combinations: `{vs['view_combinations']}`", "",
                  "Study embedding: per-projection mean of L2-normalised views, each projection re-normalised, then the available "
                  "projections averaged and re-normalised (see src/vision/aggregate_views.py)."]
    return "\n".join(lines) + "\n"
