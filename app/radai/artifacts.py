"""Read-only loaders for the saved experiment artifacts.

Nothing here computes a new result. Each loader returns exactly what a pipeline stage wrote, in a
tidy shape for plotting, and raises ``ArtifactMissing`` (with the path) when a file is absent, so a
page can show what is missing instead of an invented number.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from .paths import Paths
from src.utils.compat import zip_strict


class ArtifactMissing(FileNotFoundError):
    def __init__(self, path: Path, what: str = "") -> None:
        self.path = Path(path)
        super().__init__(f"missing artifact{f' ({what})' if what else ''}: {path}")


def _need(p: Path, what: str = "") -> Path:
    if not Path(p).is_file():
        raise ArtifactMissing(p, what)
    return Path(p)


def read_json(p: Path) -> Any:
    return json.loads(_need(p).read_text())


def read_csv(p: Path, **kw: Any) -> pd.DataFrame:
    return pd.read_csv(_need(p), **kw)


def read_yaml(p: Path) -> Any:
    return yaml.safe_load(_need(p).read_text())


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(_need(p), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- test results --------------------------------------------------------------------------------
def metrics(paths: Paths) -> dict:
    return read_json(paths.results / "test" / "metrics.json")


def conditions_long(m: dict) -> pd.DataFrame:
    """One row per (condition, metric): value and 95% bootstrap CI exactly as saved."""
    rows = []
    for cond, mets in m["conditions"].items():
        for name, v in mets.items():
            if isinstance(v, dict) and "value" in v:
                rows.append({"condition": cond, "metric": name, "value": v["value"], "lo": v.get("ci_low"), "hi": v.get("ci_high")})
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                rows.append({"condition": cond, "metric": name, "value": float(v), "lo": None, "hi": None})
    return pd.DataFrame(rows)


def paired_long(m: dict) -> pd.DataFrame:
    rows = []
    for comp, mets in m.get("paired_differences", {}).items():
        for name, v in mets.items():
            rows.append({"comparison": comp, "metric": name, "diff": v["diff"], "lo": v["ci_low"], "hi": v["ci_high"]})
    return pd.DataFrame(rows)


def per_label(paths: Paths, conditions: list[str]) -> pd.DataFrame:
    frames = []
    for c in conditions:
        fname = "oracle_at_K" if c == "oracle@K" else c
        df = read_csv(paths.results / "test" / "per_label" / f"{fname}.csv")
        frames.append(df.assign(condition=c))
    return pd.concat(frames, ignore_index=True)


def label_distribution_test(paths: Paths) -> pd.DataFrame:
    return read_csv(paths.results / "test" / "label_distribution_test.csv")


def injection(paths: Paths) -> pd.DataFrame:
    return read_csv(paths.results / "test" / "injection.csv")


def posthoc_sweep(paths: Paths) -> pd.DataFrame:
    return read_csv(paths.results / "test" / "posthoc_sweep_DESCRIPTIVE_ONLY.csv")


def run_record(paths: Paths) -> dict:
    return read_json(paths.results / "test" / "RUN_RECORD.json")


# --- design, tuning, classifier, data --------------------------------------------------------------
def val_grid(paths: Paths) -> pd.DataFrame:
    return read_csv(paths.results / "tuning" / "val_grid.csv")


def design_comparison(paths: Paths) -> pd.DataFrame:
    return read_csv(paths.results / "retrieval" / "design_comparison_val.csv")


def library_audits(paths: Paths) -> dict[str, dict]:
    out = {}
    for stage in ("design", "tune", "test"):
        p = paths.results / "retrieval" / f"library_audit_{stage}.json"
        if p.is_file():
            out[stage] = read_json(p)
    return out


def classifier_per_label(paths: Paths) -> pd.DataFrame:
    return read_csv(paths.results / "classifier" / "per_label.csv")


def dataset_summary(paths: Paths) -> dict:
    return read_json(paths.results / "dataset_summary.json")


def embedding_info(paths: Paths) -> dict:
    return read_json(paths.results / "embedding_info.json")


def embedding_subset_check(paths: Paths) -> dict:
    return read_json(paths.results / "embedding_subset_check.json")


def labeler_status(paths: Paths) -> dict:
    return read_json(paths.results / "labeler" / "validation_status.json")


def frozen_config(paths: Paths) -> dict:
    return read_yaml(paths.frozen_config)


def frozen_sha_matches(paths: Paths) -> tuple[str, bool]:
    """(sha256 of the frozen YAML, whether it matches the committed sidecar)."""
    sha = sha256_file(paths.frozen_config)
    side = paths.frozen_config.with_name(paths.frozen_config.name + ".sha256")
    expected = side.read_text().split()[0] if side.is_file() else ""
    return sha, sha == expected


def model_id(paths: Paths) -> str:
    return read_yaml(paths.default_config)["embeddings"]["model_id"]


# --- private artifacts (never committed) -----------------------------------------------------------
PRIVATE_FILES: dict[str, tuple[str, ...]] = {
    "train_image_emb": ("emb", "train_image.npy"),
    "train_text_emb": ("emb", "train_text.npy"),
    "val_image_emb": ("emb", "val_image.npy"),
    "train_uids": ("splits", "train_uids.txt"),
    "val_uids": ("splits", "val_uids.txt"),
    "train_labels": ("labels", "train_labels.parquet"),
    "val_labels": ("labels", "val_labels.parquet"),
    "classifier": ("models", "classifier.pkl"),
    "val_probs": ("probs", "val_probs.npy"),
    "studies": ("data", "studies.parquet"),
}


@dataclass(frozen=True)
class PrivateStatus:
    present: dict[str, Path]
    missing: dict[str, Path]

    def has(self, *names: str) -> bool:
        return all(n in self.present for n in names)


def private_status(paths: Paths) -> PrivateStatus:
    present, missing = {}, {}
    for name, parts in PRIVATE_FILES.items():
        p = paths.priv(*parts)
        (present if p.is_file() else missing)[name] = p
    return PrivateStatus(present, missing)


def read_uids(p: Path) -> list[str]:
    return _need(p).read_text().split()


# --- study images (optional, private) --------------------------------------------------------------
def image_dir(paths: Paths) -> Path:
    """Where local copies of dataset images may live: $RADAI_IMAGE_DIR, else <private>/images.

    Images are never committed. ``scripts/export_demo_images.py`` (run in Colab) writes downsized
    copies here; when the folder is absent the app shows an explicit 'image not available' state.
    """
    import os

    return Path(os.environ.get("RADAI_IMAGE_DIR", paths.priv("images")))


def study_views(paths: Paths, uid: str, studies: pd.DataFrame | None) -> list[tuple[str, str, Path | None]]:
    """(filename, projection, local path or None) for every view of a study."""
    if studies is None or uid not in studies.index:
        return []
    row = studies.loc[uid]
    roots = [image_dir(paths), Path(paths.priv("demo")) / str(uid)]   # downsized exports, or original demo PNGs
    out = []
    for fn, proj in zip_strict(list(row["filenames"]), list(row["projections"])):
        stem = Path(fn).name
        found = next((c for root in roots for c in (root / stem, root / (Path(stem).stem + ".jpg"), root / (Path(stem).stem + ".png"))
                      if c.is_file()), None)
        out.append((stem, str(proj), found))
    return out
