"""Pre-commit guard: refuse large files and tracked tables that contain report text.

Usage:  python scripts/check_no_data.py            # checks `git ls-files` + staged files
Install as a hook:  ln -s ../../scripts/check_no_data.py .git/hooks/pre-commit  (and chmod +x)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 1_000_000
FORBIDDEN_COLUMNS = ("report_text", "findings", "impression")
FORBIDDEN_SUFFIXES = (".npy", ".npz", ".faiss", ".parquet", ".pt", ".pth", ".bin", ".safetensors", ".dcm", ".zip")


def _json_keys(path: Path) -> set[str]:
    """All object keys (any depth, lower-cased). Values such as a list of CSV column names are not keys.

    A file that does not parse is treated as suspicious: every forbidden name found in its text counts.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        docs = [json.loads(line) for line in text.splitlines() if line.strip()] if path.suffix.lower() == ".jsonl" else [json.loads(text)]
    except ValueError:
        return {c for c in FORBIDDEN_COLUMNS if f'"{c}"' in text.lower()}
    keys: set[str] = set()
    stack = list(docs)
    while stack:
        o = stack.pop()
        if isinstance(o, dict):
            keys.update(str(k).lower() for k in o)
            stack.extend(o.values())
        elif isinstance(o, list):
            stack.extend(o)
    return keys


def tracked_files() -> list[Path]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True).stdout
    return [Path(p) for p in out.splitlines() if p]


def main() -> int:
    problems = []
    for p in tracked_files():
        if not p.exists():
            continue
        if p.suffix.lower() in FORBIDDEN_SUFFIXES:
            problems.append(f"{p}: forbidden file type")
        if p.stat().st_size > MAX_BYTES:
            problems.append(f"{p}: larger than {MAX_BYTES} bytes")
        if p.suffix.lower() == ".csv":
            header = p.read_text(encoding="utf-8", errors="ignore").split("\n", 1)[0].lower()
            if any(c in [h.strip().strip('"') for h in header.split(",")] for c in FORBIDDEN_COLUMNS):
                problems.append(f"{p}: CSV has report-text columns")
        if p.suffix.lower() in (".json", ".jsonl"):
            if _json_keys(p) & set(FORBIDDEN_COLUMNS):
                problems.append(f"{p}: JSON has report-text keys")
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and "figures" not in p.parts:
            problems.append(f"{p}: image outside figures/ (possible dataset image)")
    for msg in problems:
        print("BLOCKED:", msg, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
