"""Stage 00: inspect the raw dataset (aggregate counts only; no labels). Generates synthetic data in smoke mode."""

from __future__ import annotations

import _common  # noqa: F401  (sets sys.path)

from src.data.inspect import inspect_dataset, inspection_markdown
from src.pipeline import results, stage_logger
from src.utils.config import Config
from src.version import PIPELINE_VERSION
from src.utils.io import save_json
from src.utils.synthetic import generate_synthetic_dataset


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s00_inspect")
    root = cfg.get_path("data_root")
    synthetic = cfg["data"]["source"] == "synthetic"
    if synthetic:
        generate_synthetic_dataset(root, int(cfg["data"].get("synthetic_n_studies", 400)), int(cfg["seed"]))
        log.info("Generated synthetic IU-format data in %s (smoke mode; no real data)", root)
    p = cfg["paths"]
    info = inspect_dataset(root, p["reports_csv"], p["projections_csv"], p["images_dir"], check_images=not synthetic)
    info["code_version"] = PIPELINE_VERSION
    note = "SYNTHETIC smoke-test data (not IU X-Ray)" if synthetic else f"Kaggle IU X-Ray release at `{p['data_root']}`"
    md_path = cfg.get_path("reports_dir") / "dataset_inspection.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(inspection_markdown(info, note), encoding="utf-8")
    save_json(info, results(cfg, "dataset_inspection.json"))
    log.info("Inspection written to %s", md_path)
    return info


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
