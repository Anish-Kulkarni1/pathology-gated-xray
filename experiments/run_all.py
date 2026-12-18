"""Run the full pipeline (or selected stages) for one config.

Examples:
    python experiments/run_all.py --config configs/smoke.yaml          # synthetic CPU smoke test
    python experiments/run_all.py --config configs/default.yaml --stages 00 01 02 02b 03
    python experiments/run_all.py --config configs/default.yaml --stages 07   # single test run (needs frozen config)
"""

from __future__ import annotations

import argparse
import importlib
import time

import _common

STAGES = {
    "00": ("s00_inspect_dataset", {}),
    "01": ("s01_make_splits", {}),
    "02": ("s02_label_reports", {}),
    "02b": ("s02b_dataset_summary", {}),
    "03": ("s03_extract_embeddings", {}),
    "04": ("s04_train_classifier", {}),
    "05": ("s05_retrieval_design", {}),
    "06": ("s06_tune_on_val", {}),
    "07": ("s07_run_test", {}),
    "08": ("s08_validate_labeler", {}),
    "09": ("s09_make_figures", {}),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--stages", nargs="*", default=list(STAGES), help="subset of stage ids, e.g. 00 01 02")
    parser.add_argument("--force-retune", action="store_true", help="allow stage 06 to overwrite a frozen config (smoke runs only)")
    parser.add_argument("--allow-test-rerun", action="store_true", help="allow stage 07 to run again (recorded)")
    args = parser.parse_args()
    cfg = _common.setup(args)
    for sid in args.stages:
        module_name, _ = STAGES[sid]
        mod = importlib.import_module(module_name)
        t0 = time.time()
        print(f"=== stage {sid}: {module_name} ===", flush=True)
        if sid == "06":
            mod.main(cfg, force=args.force_retune)
        elif sid == "07":
            mod.main(cfg, allow_rerun=args.allow_test_rerun)
        else:
            mod.main(cfg)
        print(f"=== stage {sid} done in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
