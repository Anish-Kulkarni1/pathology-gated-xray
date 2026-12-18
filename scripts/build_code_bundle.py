"""Build dist/pathology-gated-xray.zip: code-only bundle for Colab (no data, caches, weights or report text)."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_DIRS = ["src", "experiments", "notebooks", "tests", "configs", "reports"]
INCLUDE_FILES = ["annotations/README.md", "README.md", "requirements.txt", "pyproject.toml"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git"}
SKIP_SUFFIX = {".npy", ".npz", ".faiss", ".parquet", ".pt", ".pth", ".bin", ".safetensors", ".ckpt", ".zip",
               ".dcm", ".pkl", ".env", ".pem", ".key", ".pyc", ".csv", ".jsonl"}
SKIP_NAMES = {"dataset_inspection.md", "dataset_summary.md"}  # regenerated from data; produced on Colab


def main() -> Path:
    files = [p.relative_to(ROOT) for d in INCLUDE_DIRS for p in sorted((ROOT / d).rglob("*"))
             if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_PARTS)
             and p.suffix.lower() not in SKIP_SUFFIX and p.name not in SKIP_NAMES]
    files += [Path(f) for f in INCLUDE_FILES]
    out = ROOT / "dist" / "pathology-gated-xray.zip"
    out.parent.mkdir(exist_ok=True)
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in files:
            z.write(ROOT / rel, f"pathology-gated-xray/{rel.as_posix()}")
    print(f"{out} ({out.stat().st_size} bytes, {len(files)} files)")
    return out


if __name__ == "__main__":
    main()
