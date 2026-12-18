import inspect

import numpy as np
import pandas as pd
import pytest

from src.data import access
from src.data.integrity import DataIntegrityError, check_library_train_only
from src.data.loader_kaggle import load_studies
from src.data.splits import make_splits
from src.utils.config import load_config
from src.utils.synthetic import generate_synthetic_dataset

RATIOS = {"train": 0.7, "val": 0.15, "test": 0.15}


# --- splits ---------------------------------------------------------------------------------------
def test_splits_disjoint_deterministic_and_sized():
    uids = [str(i) for i in range(1000)]
    a, b = make_splits(uids, RATIOS, 42), make_splits(uids, RATIOS, 42)
    assert a == b
    assert not (set(a["train"]) & set(a["val"]) or set(a["train"]) & set(a["test"]) or set(a["val"]) & set(a["test"]))
    assert sum(len(v) for v in a.values()) == 1000
    assert abs(len(a["train"]) - 700) <= 1 and abs(len(a["val"]) - 150) <= 1
    assert make_splits(uids, RATIOS, 7) != a


def test_split_function_takes_no_label_input():
    assert list(inspect.signature(make_splits).parameters) == ["uids", "ratios", "seed"]


def test_splits_reject_duplicate_uids():
    with pytest.raises(ValueError):
        make_splits(["1", "1", "2"], RATIOS, 0)


def test_views_never_separated(tmp_path):
    generate_synthetic_dataset(tmp_path, 50, 0)
    studies, _ = load_studies(tmp_path, require_images=False)
    splits = make_splits(studies["uid"].tolist(), RATIOS, 0)
    proj = pd.read_csv(tmp_path / "indiana_projections.csv", dtype={"uid": str})
    # every image row's study appears in exactly one split, so all its views travel together
    for uid in proj["uid"]:
        assert sum(uid in set(us) for us in splits.values()) == 1


# --- loader integrity -------------------------------------------------------------------------------
def _write(tmp_path, reports, proj):
    pd.DataFrame(reports).to_csv(tmp_path / "indiana_reports.csv", index=False)
    pd.DataFrame(proj).to_csv(tmp_path / "indiana_projections.csv", index=False)


def test_loader_rejects_missing_column(tmp_path):
    _write(tmp_path, [{"uid": "1", "findings": "x"}], [{"uid": "1", "filename": "a.png", "projection": "Frontal"}])
    with pytest.raises(DataIntegrityError, match="impression"):
        load_studies(tmp_path, require_images=False)


def test_loader_rejects_duplicate_filename(tmp_path):
    _write(tmp_path, [{"uid": "1", "findings": "x", "impression": "y"}, {"uid": "2", "findings": "x", "impression": "y"}],
           [{"uid": "1", "filename": "a.png", "projection": "Frontal"}, {"uid": "2", "filename": "a.png", "projection": "Frontal"}])
    with pytest.raises(DataIntegrityError, match="duplicated filename"):
        load_studies(tmp_path, require_images=False)


def test_loader_rejects_orphan_image_in_strict_mode(tmp_path):
    _write(tmp_path, [{"uid": "1", "findings": "x", "impression": "y"}],
           [{"uid": "1", "filename": "a.png", "projection": "Frontal"}, {"uid": "9", "filename": "b.png", "projection": "Frontal"}])
    with pytest.raises(DataIntegrityError, match="absent from the reports"):
        load_studies(tmp_path, require_images=False, drop_orphan_images=False)
    studies, stats = load_studies(tmp_path, require_images=False, drop_orphan_images=True)
    assert stats["orphan_image_rows_dropped"] == 1 and len(studies) == 1


def test_loader_drops_empty_reports_and_keeps_deid(tmp_path):
    _write(tmp_path, [{"uid": "1", "findings": "XXXX normal.", "impression": ""}, {"uid": "2", "findings": "", "impression": ""}],
           [{"uid": "1", "filename": "a.png", "projection": "Frontal"}, {"uid": "2", "filename": "b.png", "projection": "Frontal"}])
    studies, stats = load_studies(tmp_path, require_images=False)
    assert studies["uid"].tolist() == ["1"] and stats["empty_report_dropped"] == 1
    assert "XXXX" in studies.loc[0, "report_text"]


def test_library_train_only_check():
    check_library_train_only(["1", "2"], ["1", "2", "3"])
    with pytest.raises(DataIntegrityError):
        check_library_train_only(["1", "4"], ["1", "2", "3"])


# --- SplitGuard -------------------------------------------------------------------------------------
def _cfg(tmp_path):
    return load_config("configs/smoke.yaml", overrides={"paths": {"cache_dir": str(tmp_path / "cache"), "frozen_config": str(tmp_path / "frozen.yaml")}})


def test_guard_blocks_test_reads_before_freeze(tmp_path):
    cfg = _cfg(tmp_path)
    p = access.write_path(cfg, "labels", "test", "labels.parquet")
    p.write_text("x")
    assert "sealed" in p.parts
    with pytest.raises(access.SealedSplitError):
        access.read_path(cfg, "labels", "test", "labels.parquet", stage="tune")
    with pytest.raises(access.SealedSplitError):  # right stage, but no frozen config
        access.read_path(cfg, "labels", "test", "labels.parquet", stage=access.TEST_STAGE)


def test_guard_rejects_hash_mismatch_and_accepts_valid(tmp_path):
    cfg = _cfg(tmp_path)
    access.write_path(cfg, "labels", "test", "labels.parquet").write_text("x")
    frozen, sha = access.frozen_paths(cfg)
    frozen.write_text("a: 1\n")
    sha.write_text("0" * 64)
    with pytest.raises(access.SealedSplitError, match="mismatch"):
        access.read_path(cfg, "labels", "test", "labels.parquet", stage=access.TEST_STAGE)
    from src.utils.io import sha256_file

    sha.write_text(sha256_file(frozen))
    assert access.read_path(cfg, "labels", "test", "labels.parquet", stage=access.TEST_STAGE).exists()


def test_guard_allows_train_val_reads(tmp_path):
    cfg = _cfg(tmp_path)
    access.write_path(cfg, "labels", "val", "labels.parquet").write_text("x")
    assert access.read_path(cfg, "labels", "val", "labels.parquet", stage="tune").exists()


def test_view_aggregation_unit_norm():
    from src.vision.aggregate_views import aggregate_study_embeddings

    rng = np.random.default_rng(0)
    v = rng.normal(size=(5, 8))
    out = aggregate_study_embeddings(v, ["a", "a", "b", "c", "c"], ["a", "b", "c"], ["Frontal", "Lateral", "Frontal", "Frontal", "Lateral"])
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0)
    fo = aggregate_study_embeddings(v, ["a", "a", "b", "c", "c"], ["a"], ["Frontal", "Lateral", "Frontal", "Frontal", "Lateral"], frontal_only=True)
    assert np.allclose(fo[0], v[0] / np.linalg.norm(v[0]), atol=1e-6)


def test_unlisted_image_files_recorded_and_excluded(tmp_path):
    import pandas as pd

    from src.data.inspect import inspect_dataset
    from src.data.integrity import investigate_unlisted_images, uid_from_kaggle_filename
    from src.data.loader_kaggle import load_studies

    img = tmp_path / "images" / "images_normalized"
    img.mkdir(parents=True)
    pd.DataFrame({"uid": ["1", "2", "3"], "MeSH": ["normal"] * 3, "Problems": ["normal"] * 3,
                  "findings": ["Heart normal.", None, "Lungs clear."], "impression": ["No acute disease.", None, ""]}
                 ).to_csv(tmp_path / "indiana_reports.csv", index=False)
    pd.DataFrame({"uid": ["1", "1", "2", "3"], "filename": ["1_IM-1.dcm.png", "1_IM-2.dcm.png", "2_IM-1.dcm.png", "3_IM-1.dcm.png"],
                  "projection": ["Frontal", "Lateral", "Frontal", "Lateral"]}).to_csv(tmp_path / "indiana_projections.csv", index=False)
    for f, b in [("1_IM-1.dcm.png", b"A"), ("1_IM-2.dcm.png", b"B"), ("2_IM-1.dcm.png", b"C"), ("3_IM-1.dcm.png", b"D"),
                 ("1_IM-9.dcm.png", b"A"), ("9_IM-1.dcm.png", b"Z")]:
        (img / f).write_bytes(b)

    assert uid_from_kaggle_filename("1_IM-9.dcm.png") == "1" and uid_from_kaggle_filename("odd.png") is None
    proj = pd.read_csv(tmp_path / "indiana_projections.csv", dtype={"uid": str})
    rows = {r["filename"]: r for r in investigate_unlisted_images(img, proj, {"1", "2", "3"})}
    assert set(rows) == {"1_IM-9.dcm.png", "9_IM-1.dcm.png"}
    assert rows["1_IM-9.dcm.png"]["byte_identical_to_listed"] == ["1_IM-1.dcm.png"]
    assert rows["9_IM-1.dcm.png"]["uid_in_reports_csv"] is False
    assert all(r["decision"] == "excluded" and not r["mapping_established"] for r in rows.values())

    studies, stats = load_studies(tmp_path)
    used = {f for fs in studies["filenames"] for f in fs}
    assert "1_IM-9.dcm.png" not in used and "9_IM-1.dcm.png" not in used
    assert stats["unlisted_image_filenames"] == ["1_IM-9.dcm.png", "9_IM-1.dcm.png"]
    assert stats["empty_report_dropped"] == 1 and studies["uid"].tolist() == ["1", "3"]
    assert studies.set_index("uid").loc["3", "projections"] == ["Lateral"]  # lateral-only study kept

    info = inspect_dataset(tmp_path, "indiana_reports.csv", "indiana_projections.csv", "images/images_normalized")
    ex = info["study_exclusions"]
    assert ex["excluded_empty_findings_and_impression"] == 1 and ex["usable_studies"] == 2
    assert ex["excluded_image_files_not_in_projections_csv"] == 2
    assert info["usable_view_structure"]["lateral_only"] == 1 and info["usable_view_structure"]["frontal_and_lateral"] == 1
