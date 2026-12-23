"""Loader for the Kaggle "Chest X-rays (Indiana University)" release.

Expected layout (verified by ``experiments/00_inspect_dataset.py`` before use)::

    <data_root>/indiana_reports.csv       uid, MeSH, Problems, image, indication, comparison, findings, impression
    <data_root>/indiana_projections.csv   uid, filename, projection
    <data_root>/images/images_normalized/<filename>.png

The study unit is ``uid``. All views of a study are kept together and aggregated downstream.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.integrity import DataIntegrityError, check_projections, check_reports
from src.data.text import canonical_report, count_deid_tokens
from src.utils.logging import get_logger

log = get_logger(__name__)


def read_raw_tables(data_root: Path, reports_csv: str, projections_csv: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rpath, ppath = data_root / reports_csv, data_root / projections_csv
    for p in (rpath, ppath):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Download the Kaggle 'Chest X-rays (Indiana University)' release and set "
                "paths.data_root (or PGX_DATA_ROOT) to the unzipped folder. See README 'Dataset setup'."
            )
    reports = pd.read_csv(rpath, dtype={"uid": str})
    projections = pd.read_csv(ppath, dtype={"uid": str})
    reports["uid"] = reports["uid"].astype(str).str.strip()
    projections["uid"] = projections["uid"].astype(str).str.strip()
    return reports, projections


def resolve_images_dir(data_root: Path, images_dir: str, sample_filename: str | None) -> Path:
    """Return the configured image directory, or locate the directory containing ``sample_filename``."""
    candidate = data_root / images_dir
    if candidate.is_dir():
        return candidate
    if sample_filename:
        for hit in data_root.rglob(sample_filename):
            log.warning("images_dir %s not found; using %s (located via %s)", candidate, hit.parent, sample_filename)
            return hit.parent
    raise FileNotFoundError(f"Image directory not found: {candidate}")


def load_studies(
    data_root: Path,
    reports_csv: str = "indiana_reports.csv",
    projections_csv: str = "indiana_projections.csv",
    images_dir: str = "images/images_normalized",
    require_images: bool = True,
    drop_orphan_images: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Build the study table: one row per uid with its views and canonical report text.

    Returns ``(studies, stats)`` where ``stats`` records every dropped row and why.
    """
    reports, projections = read_raw_tables(data_root, reports_csv, projections_csv)
    check_reports(reports)
    all_listed = set(projections["filename"].astype(str))  # before any filtering
    projections, stats = check_projections(projections, set(reports["uid"]), drop_orphans=drop_orphan_images)

    stats["n_report_rows"] = int(len(reports))
    stats["n_image_rows"] = int(len(projections))

    if require_images:
        img_dir = resolve_images_dir(data_root, images_dir, projections["filename"].iloc[0] if len(projections) else None)
        exists = projections["filename"].map(lambda f: (img_dir / f).is_file())
        stats["missing_image_files_dropped"] = int((~exists).sum())
        projections = projections.loc[exists].copy()
        projections["path"] = projections["filename"].map(lambda f: str(img_dir / f))
        # Only files listed in the projections CSV are ever used: an unlisted file has no recorded
        # uid-projection link, so it is excluded (see integrity.investigate_unlisted_images).
        unlisted = sorted(p.name for p in img_dir.iterdir() if p.is_file() and p.name not in all_listed and p.suffix.lower() == ".png")
        stats["unlisted_image_files_excluded"] = len(unlisted)
        stats["unlisted_image_filenames"] = unlisted
        if unlisted:
            log.warning("Excluding %d image file(s) not listed in %s: %s", len(unlisted), projections_csv, unlisted)
    else:
        stats["missing_image_files_dropped"] = 0
        projections["path"] = ""

    views = (
        projections.sort_values(["uid", "projection", "filename"])
        .groupby("uid")
        .agg(filenames=("filename", list), projections=("projection", list), paths=("path", list))
    )

    df = reports.copy()
    df["report_text"] = [canonical_report(f, i) for f, i in zip(df["findings"], df["impression"], strict=True)]
    empty = df["report_text"].str.len() == 0
    stats["empty_report_dropped"] = int(empty.sum())
    df = df.loc[~empty]

    df = df.merge(views, left_on="uid", right_index=True, how="left")
    no_img = df["filenames"].isna()
    stats["no_image_study_dropped"] = int(no_img.sum())
    df = df.loc[~no_img].copy()

    for col in ("MeSH", "Problems"):
        if col not in df.columns:
            df[col] = ""
    df["n_views"] = df["filenames"].map(len)
    df["deid_tokens"] = df["report_text"].map(count_deid_tokens)
    keep = ["uid", "findings", "impression", "report_text", "MeSH", "Problems", "filenames", "projections", "paths", "n_views", "deid_tokens"]
    df = df[keep].sort_values("uid").reset_index(drop=True)

    if df.empty:
        raise DataIntegrityError("No usable studies after integrity filtering.")
    stats["n_studies"] = int(len(df))
    stats["n_views"] = int(df["n_views"].sum())
    log.info("Loaded %d studies with %d views (%s)", stats["n_studies"], stats["n_views"], stats)
    return df, stats
