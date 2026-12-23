"""Split-aware artifact access with test sealing (``SplitGuard``).

Every per-split artifact (labels, embeddings, probabilities, per-study outputs) is addressed through
this module. Test artifacts live under ``<cache>/sealed/`` and can be *read* only by the
``test_eval`` stage, and only when a frozen configuration exists whose sha256 matches its sidecar.
Writing test artifacts (e.g. caching labels or embeddings) is allowed.

This is a discipline mechanism against accidental test leakage during development and tuning, not
a security boundary: the raw CSVs are of course on disk.
"""

from __future__ import annotations

from pathlib import Path

from src.utils.config import Config
from src.utils.io import sha256_file

TEST_STAGE = "test_eval"


class SealedSplitError(PermissionError):
    """Raised when a pre-freeze stage tries to read sealed test artifacts."""


def cache_root(cfg: Config) -> Path:
    return cfg.get_path("cache_dir")


def frozen_paths(cfg: Config) -> tuple[Path, Path]:
    p = cfg.get_path("frozen_config")
    return p, p.with_suffix(p.suffix + ".sha256")


def verify_frozen(cfg: Config) -> str:
    """Return the frozen config's sha256 if it exists and matches its sidecar; raise otherwise."""
    cfg_path, sha_path = frozen_paths(cfg)
    if not cfg_path.exists() or not sha_path.exists():
        raise SealedSplitError(f"No frozen configuration at {cfg_path}. Run the val tuning stage (06) first.")
    actual = sha256_file(cfg_path)
    expected = sha_path.read_text().strip()
    if actual != expected:
        raise SealedSplitError(f"Frozen config hash mismatch: file {actual[:12]}… vs recorded {expected[:12]}…; refusing to touch test.")
    return actual


def artifact_path(cfg: Config, kind: str, split: str, filename: str) -> Path:
    """Location of a per-split artifact; test artifacts are placed under ``sealed/``."""
    base = cache_root(cfg) / ("sealed" if split == "test" else "") / kind
    return base / f"{split}_{filename}"


def write_path(cfg: Config, kind: str, split: str, filename: str) -> Path:
    path = artifact_path(cfg, kind, split, filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_path(cfg: Config, kind: str, split: str, filename: str, stage: str) -> Path:
    """Path for reading; enforces the seal for ``split == 'test'``."""
    if split == "test":
        if stage != TEST_STAGE:
            raise SealedSplitError(f"Stage '{stage}' may not read sealed test artifact '{kind}/{filename}'.")
        verify_frozen(cfg)
    path = artifact_path(cfg, kind, split, filename)
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact {path}; run the stage that produces '{kind}'.")
    return path
