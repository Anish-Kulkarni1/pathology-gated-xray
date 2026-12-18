"""Stage 08: labeler validation against the student's manual annotations (if present).

Reads ``<cache>/annotations/labeler_validation_filled.csv``. Until it exists with complete rows, writes a
"pending manual annotation" status and NO metrics. Groups S and E are reported separately.
"""

from __future__ import annotations

import _common  # noqa: F401
import numpy as np
import pandas as pd

from src.nlp.annotation import metrics_by_group, read_annotations
from src.pipeline import cache, load_labels, results, stage_logger
from src.utils.config import Config
from src.utils.io import save_csv, save_json

STAGE = "validate_labeler"


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s08_validate")
    path = cache(cfg) / "annotations" / "labeler_validation_filled.csv"
    if not path.exists():
        status = {"status": "pending manual annotation", "expected_file": str(path.relative_to(cache(cfg)))}
        save_json(status, results(cfg, "labeler", "validation_status.json"))
        log.info("No filled annotation file at %s: labeler validation pending.", path)
        return status
    annotated, problems = read_annotations(pd.read_csv(path, dtype={"uid": str}, keep_default_na=False))
    if annotated.empty:
        status = {"status": "pending manual annotation", "problems": problems}
        save_json(status, results(cfg, "labeler", "validation_status.json"))
        return status
    pred: dict[str, np.ndarray] = {}
    for split in ("train", "val"):
        uids, states = load_labels(cfg, split, STAGE)
        pred.update(dict(zip(uids, states, strict=True)))
    missing = [u for u in annotated["uid"] if u not in pred]
    if missing:
        raise ValueError(f"annotated uids not in train/val: {missing[:5]}")
    by_group = metrics_by_group(annotated, pred, int(cfg["annotation"]["min_support_for_f1"]))
    summary = {"status": "complete" if not problems else "complete with problems", "problems": problems, "groups": {}}
    for grp, res in by_group.items():
        save_csv(res["per_label"], results(cfg, "labeler", f"validation_group_{grp}_per_label.csv"))
        save_csv(res["confusion"], results(cfg, "labeler", f"validation_group_{grp}_confusion.csv"))
        summary["groups"][grp] = res["summary"]
    save_json(summary, results(cfg, "labeler", "validation_status.json"))
    log.info("Labeler validation: %s", summary)
    return summary


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
