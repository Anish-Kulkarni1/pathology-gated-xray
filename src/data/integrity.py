"""Dataset integrity checks. Fatal problems raise ``DataIntegrityError``; the rest are recorded."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

REPORTS_REQUIRED = ("uid", "findings", "impression")
PROJECTIONS_REQUIRED = ("uid", "filename", "projection")


class DataIntegrityError(RuntimeError):
    """Raised when the dataset violates an invariant the pipeline relies on."""


def require_columns(df: pd.DataFrame, required: Iterable[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataIntegrityError(
            f"{name} is missing required column(s) {missing}; found columns {list(df.columns)}. "
            "Check that the Kaggle 'Chest X-rays (Indiana University)' release is unpacked unchanged."
        )


def check_reports(reports: pd.DataFrame) -> None:
    require_columns(reports, REPORTS_REQUIRED, "reports CSV")
    dup = reports["uid"][reports["uid"].duplicated()]
    if len(dup):
        raise DataIntegrityError(f"reports CSV has {len(dup)} duplicated uid(s), e.g. {dup.iloc[:5].tolist()}")


def check_projections(projections: pd.DataFrame, report_uids: set[str], drop_orphans: bool) -> tuple[pd.DataFrame, dict]:
    """Validate the image table. Duplicate filenames are always fatal; orphans fatal unless ``drop_orphans``."""
    require_columns(projections, PROJECTIONS_REQUIRED, "projections CSV")
    dup = projections["filename"][projections["filename"].duplicated()]
    if len(dup):
        raise DataIntegrityError(
            f"projections CSV has {len(dup)} duplicated filename(s) (an image would belong to >1 study), "
            f"e.g. {dup.iloc[:5].tolist()}"
        )
    orphan_mask = ~projections["uid"].isin(report_uids)
    n_orphans = int(orphan_mask.sum())
    if n_orphans and not drop_orphans:
        raise DataIntegrityError(
            f"{n_orphans} image row(s) reference a uid absent from the reports CSV, "
            f"e.g. {projections.loc[orphan_mask, 'uid'].iloc[:5].tolist()}. "
            "Set data.drop_orphan_images: true to drop and record them."
        )
    return projections.loc[~orphan_mask].copy(), {"orphan_image_rows_dropped": n_orphans}


def check_split_disjoint(splits: dict[str, Sequence[str]]) -> None:
    names = list(splits)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = set(splits[a]) & set(splits[b])
            if overlap:
                raise DataIntegrityError(f"uid(s) in both '{a}' and '{b}' splits: {sorted(overlap)[:5]}")


def check_library_train_only(library_uids: Sequence[str], train_uids: Sequence[str],
                             held_out_uids: Sequence[str] = ()) -> None:
    """The retrieval library may contain TRAIN studies only: no val/test uid, no duplicates."""
    extra = set(library_uids) - set(train_uids)
    if extra:
        raise DataIntegrityError(f"retrieval library contains {len(extra)} non-train uid(s), e.g. {sorted(extra)[:5]}")
    leaked = set(library_uids) & set(held_out_uids)
    if leaked:
        raise DataIntegrityError(f"retrieval library contains {len(leaked)} val/test uid(s), e.g. {sorted(leaked)[:5]}")
    if len(set(library_uids)) != len(library_uids):
        raise DataIntegrityError("retrieval library contains duplicated uids")


def uid_from_kaggle_filename(filename: str) -> str | None:
    """Kaggle IU file names look like ``<uid>_IM-xxxx-xxxx.dcm.png``; return the ``<uid>`` prefix if present."""
    head = str(filename).split("_", 1)[0]
    return head if head.isdigit() and "_" in str(filename) else None


def investigate_unlisted_images(images_dir, projections: pd.DataFrame, report_uids: set[str]) -> list[dict]:
    """Describe image files on disk that ``indiana_projections.csv`` does not list.

    A valid study mapping needs a projections-CSV row (uid AND projection). A file-name prefix alone only
    suggests a uid and gives no projection, so such files are always excluded. As a further check, each
    unlisted file is hashed and compared against the listed images of the suggested study, which shows
    whether it is a byte-identical copy of an image already in the dataset.
    """
    import hashlib
    from pathlib import Path

    images_dir = Path(images_dir)
    listed = set(projections["filename"].astype(str))
    unlisted = sorted(p.name for p in images_dir.iterdir() if p.is_file() and p.name not in listed)

    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    rows = []
    for name in unlisted:
        uid = uid_from_kaggle_filename(name)
        same_uid = projections.loc[projections["uid"] == uid, "filename"].astype(str).tolist() if uid else []
        h = digest(images_dir / name)
        dup_of = [f for f in same_uid if (images_dir / f).is_file() and digest(images_dir / f) == h]
        rows.append({
            "filename": name,
            "size_bytes": int((images_dir / name).stat().st_size),
            "uid_from_filename": uid,
            "uid_in_reports_csv": bool(uid in report_uids) if uid else False,
            "listed_images_for_that_uid": len(same_uid),
            "byte_identical_to_listed": dup_of,
            "mapping_established": False,
            "decision": "excluded",
            "reason": "not listed in projections CSV: no projection (frontal/lateral) is recorded, so no valid study mapping",
        })
    return rows
