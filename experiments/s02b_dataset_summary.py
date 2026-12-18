"""Stage 02b: dataset summary from the stage 00-02 outputs (cheap; no re-splitting, no re-labeling, no images read)."""

from __future__ import annotations

import _common  # noqa: F401

from src.data.summary import write_dataset_summary
from src.pipeline import stage_logger
from src.utils.config import Config


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s02b_summary")
    out = write_dataset_summary(cfg)
    log.info("Dataset summary written to %s and %s", out["summary_md"], out["summary_json"])
    return {k: str(v) for k, v in out.items()}


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
