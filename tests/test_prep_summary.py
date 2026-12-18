"""Stages 00 -> 01 -> 02 -> 02b on a tiny Kaggle-format dataset with fake image files (no real data, no model)."""

import importlib
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


@pytest.fixture
def prep_env(tmp_path, monkeypatch):
    from src.utils.config import load_config
    from src.utils.synthetic import generate_synthetic_dataset

    data = tmp_path / "data"
    generate_synthetic_dataset(data, 240, 0)
    (data / "synthetic_truth.csv").unlink()
    rep = pd.read_csv(data / "indiana_reports.csv", dtype={"uid": str})
    rep.loc[:1, ["findings", "impression"]] = None                       # 2 empty reports
    rep.to_csv(data / "indiana_reports.csv", index=False)
    proj = pd.read_csv(data / "indiana_projections.csv", dtype={"uid": str})
    img = data / "images" / "images_normalized"
    img.mkdir(parents=True)
    for i, f in enumerate(proj["filename"]):
        (img / f).write_bytes(f"png{i}".encode())
    (img / "777_IM-0001.dcm.png").write_bytes(b"unlisted")              # unlisted file

    for var, sub in [("PGX_DATA_ROOT", "data"), ("PGX_CACHE_DIR", "cache"), ("PGX_RESULTS_DIR", "results"), ("PGX_REPORTS_DIR", "reports")]:
        monkeypatch.setenv(var, str(tmp_path / sub))
    monkeypatch.setenv("PGX_IMAGES_DIR", "images/images_normalized")
    cfg = load_config(ROOT / "configs" / "default.yaml")
    return cfg, tmp_path


def _run(cfg, *stages):
    from run_all import STAGES

    for sid in stages:
        importlib.import_module(STAGES[sid][0]).main(cfg)


def test_summary_written_from_stage_outputs(prep_env):
    from src.data.summary import expected_paths, prep_outputs_current

    cfg, tmp = prep_env
    _run(cfg, "00", "01", "02")
    assert not (tmp / "reports" / "dataset_summary.md").exists()           # only stage 02b writes it
    current, reasons = prep_outputs_current(cfg)
    assert current, reasons
    _run(cfg, "02b")

    P = expected_paths(cfg)
    assert all(v.exists() for v in P.values()), [k for k, v in P.items() if not v.exists()]
    assert "/sealed/" in str(P["test_labels_sealed"]) and not (tmp / "cache" / "labels" / "test_labels.parquet").exists()
    assert P["annotation_template"] == tmp / "cache" / "annotations" / "labeler_validation_template.csv"

    s = json.loads(P["summary_json"].read_text())
    assert s["exclusions"]["excluded_empty_findings_and_impression"] == 2
    assert [r["filename"] for r in s["unlisted_image_files"]] == ["777_IM-0001.dcm.png"]
    assert s["usable_studies"] == 238 and sum(s["split_counts"].values()) == 238
    assert s["annotation_template"]["test_uids_in_template"] == 0 and s["annotation_template"]["rows"] == 50
    assert all(s["consistency_checks"].values())
    assert "path" not in s["annotation_template"]                         # no Drive paths in the public JSON
    md = P["summary_md"].read_text()
    for needle in ("777_IM-0001.dcm.png", "findings AND impression both empty: 2", "| train |", "| test |",
                   "Image aggregation", "patient-ID column present: **False**", "PASS: test labels only in sealed cache"):
        assert needle in md, needle
    assert "No acute" not in md and "XXXX" not in md                       # no report text in the summary


def test_prep_outputs_detect_changed_source_and_stale_inspection(prep_env):
    from src.data.summary import StaleArtifactError, build_dataset_summary, expected_paths, prep_outputs_current

    cfg, tmp = prep_env
    current, reasons = prep_outputs_current(cfg)
    assert not current and any("missing" in r for r in reasons)
    _run(cfg, "00", "01", "02")
    assert prep_outputs_current(cfg)[0]

    insp = expected_paths(cfg)["inspection_json"]
    old = json.loads(insp.read_text())
    old.pop("unlisted_image_files")
    insp.write_text(json.dumps(old))
    with pytest.raises(StaleArtifactError):
        build_dataset_summary(cfg)

    csv = tmp / "data" / "indiana_projections.csv"
    csv.write_text(csv.read_text() + "\n")
    current, reasons = prep_outputs_current(cfg)
    assert not current and any("changed" in r for r in reasons)


def test_template_not_overwritten_on_relabel(prep_env):
    from src.data.summary import expected_paths

    cfg, _ = prep_env
    _run(cfg, "00", "01", "02")
    t = expected_paths(cfg)["annotation_template"]
    t.write_text(t.read_text() + "# annotator edits\n")
    _run(cfg, "02")
    assert t.read_text().endswith("# annotator edits\n")
