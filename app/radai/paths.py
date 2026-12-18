"""Where RAD-AI looks for artifacts.

Two kinds of artifact, kept apart on purpose:

* **Public, aggregate** results (committed to git): ``results/<run>/``, ``reports/figures/``,
  ``configs/frozen/``. Every number the dashboard shows comes from these files.
* **Private, dataset-derived** artifacts (never committed): embeddings, label matrices, the trained
  classifier and report text. They live in a cache directory (default ``cache/real``; on Colab or
  locally point ``RADAI_PRIVATE_DIR`` at a copy of ``MyDrive/pgx/cache``). Pages that need them
  degrade to an explanatory message when they are absent.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    repo: Path
    run: str
    private: Path

    # --- public, committed ---------------------------------------------------------------------
    @property
    def results(self) -> Path:
        return self.repo / "results" / self.run

    @property
    def figures(self) -> Path:
        return self.repo / "reports" / "figures"

    @property
    def reports(self) -> Path:
        return self.repo / "reports"

    @property
    def frozen_config(self) -> Path:
        return self.repo / "configs" / "frozen" / "frozen_config.yaml"

    @property
    def default_config(self) -> Path:
        return self.repo / "configs" / "default.yaml"

    # --- private, never committed --------------------------------------------------------------
    def priv(self, *parts: str) -> Path:
        return self.private.joinpath(*parts)

    def rel(self, p: Path) -> str:
        """Path shown to the user as the source of a number (repo-relative when possible)."""
        try:
            return str(p.resolve().relative_to(self.repo))
        except ValueError:
            return str(p)


def get_paths() -> Paths:
    repo = Path(os.environ.get("RADAI_REPO", REPO_ROOT))
    private = Path(os.environ.get("RADAI_PRIVATE_DIR", repo / "cache" / "real"))
    return Paths(repo=repo, run=os.environ.get("RADAI_RUN", "full"), private=private)
