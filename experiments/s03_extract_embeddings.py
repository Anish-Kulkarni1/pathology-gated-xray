"""Stage 03: frozen BiomedCLIP embeddings (or synthetic / cached), aggregated to study level per split.

``--subset N`` runs the Colab GPU sanity check on N studies instead (dimension, unit norm, frozen state,
run-to-run determinism, cache round-trip) and writes nothing into the main cache.
"""

from __future__ import annotations

import _common  # noqa: F401
import numpy as np
import pandas as pd

from src.data.splits import SPLITS
from src.pipeline import cache, load_all_studies, results, save_embeddings, split_uids, stage_logger, studies_path
from src.utils.config import Config
from src.utils.io import save_json, sha256_file, sha256_text
from src.utils.synthetic import synthetic_embeddings
from src.vision.aggregate_views import aggregate_study_embeddings, l2_normalize
from src.vision.embed import EmbeddingCache, embed_image_files, embed_texts


def _view_table(studies: pd.DataFrame) -> pd.DataFrame:
    rows = [{"uid": u, "filename": f, "projection": pr, "path": pa}
            for u, fs, prs, pas in zip(studies["uid"], studies["filenames"], studies["projections"], studies["paths"], strict=True)
            for f, pr, pa in zip(fs, prs, pas, strict=True)]
    return pd.DataFrame(rows)


def _raw_embeddings(cfg: Config, studies: pd.DataFrame, views: pd.DataFrame, log) -> tuple[np.ndarray, np.ndarray, dict]:
    e = cfg["embeddings"]
    key = sha256_text(f"{e['source']}|{e['model_id']}|{e['context_length']}|{sha256_file(studies_path(cfg))}")[:16]
    store = EmbeddingCache(cache(cfg) / "sealed" / "raw_embeddings", key)  # all splits -> sealed area
    if store.has("views") and store.has("texts"):
        log.info("Using cached raw embeddings %s", store.dir)
        v, _ = store.load("views")
        t, _ = store.load("texts")
        return v, t, {"cache_key": key, "reused": True}
    if e["source"] == "cached":
        raise FileNotFoundError(f"embeddings.source=cached but no cache at {store.dir}")
    info: dict = {"cache_key": key, "reused": False}
    if e["source"] == "synthetic":
        truth = pd.read_csv(cfg.get_path("data_root") / "synthetic_truth.csv", dtype={"uid": str})
        truth = truth.set_index("uid").loc[studies["uid"]].reset_index()
        v, t = synthetic_embeddings(truth, views, int(e["synthetic_dim"]), int(cfg["seed"]))
    elif e["source"] == "biomedclip":
        from src.vision.biomedclip import FrozenBiomedCLIP, assert_frozen

        enc = FrozenBiomedCLIP.load(e["model_id"], e["device"], int(e["context_length"]))
        assert_frozen(enc.model)
        v = embed_image_files(enc, views["path"].tolist(), int(e["batch_size"]))
        t, trunc = embed_texts(enc, studies["report_text"].tolist(), int(e["batch_size"]))
        info["text_truncation"] = trunc
        info["device"] = enc.device
    else:
        raise ValueError(f"unknown embeddings.source {e['source']}")
    info["dim"] = int(v.shape[1])
    store.save("views", v, views[["uid", "filename", "projection"]], info)
    store.save("texts", t, studies[["uid"]], info)
    return v, t, info


def subset_check(cfg: Config, n: int, log) -> dict:
    """Colab GPU sanity check on n real studies."""
    import torch

    from src.vision.biomedclip import FrozenBiomedCLIP, assert_frozen

    e = cfg["embeddings"]
    studies = load_all_studies(cfg).head(n)
    views = _view_table(studies)
    enc = FrozenBiomedCLIP.load(e["model_id"], e["device"], int(e["context_length"]))
    assert_frozen(enc.model)
    v1 = embed_image_files(enc, views["path"].tolist(), 16)
    v2 = embed_image_files(enc, views["path"].tolist(), 16)
    t1, trunc = embed_texts(enc, studies["report_text"].tolist(), 16)
    study = aggregate_study_embeddings(v1, views["uid"], studies["uid"], views["projection"])
    store = EmbeddingCache(cache(cfg) / "emb_check", "subset")
    store.save("views", v1, views[["uid", "filename", "projection"]])
    v3, _ = store.load("views")
    report = {
        "n_studies": int(len(studies)), "n_views": int(len(views)), "device": enc.device, "torch": torch.__version__,
        "image_dim": int(v1.shape[1]), "text_dim": int(t1.shape[1]),
        "image_unit_norm_max_dev": float(np.abs(np.linalg.norm(v1, axis=1) - 1).max()),
        "study_unit_norm_max_dev": float(np.abs(np.linalg.norm(study, axis=1) - 1).max()),
        "determinism_max_abs_diff": float(np.abs(v1 - v2).max()),
        "cache_roundtrip_max_abs_diff": float(np.abs(v1 - v3).max()),
        "frozen_ok": True, "text_truncation": trunc,
        "mean_matched_image_text_cosine": float(np.mean(np.sum(study * t1, axis=1))),
    }
    report["passed"] = (report["image_dim"] == report["text_dim"] and report["image_unit_norm_max_dev"] < 1e-4
                        and report["determinism_max_abs_diff"] < 1e-5 and report["cache_roundtrip_max_abs_diff"] == 0.0)
    save_json(report, results(cfg, "embedding_subset_check.json"))
    log.info("Embedding subset check: %s", report)
    if not report["passed"]:
        raise RuntimeError(f"Embedding subset check failed: {report}")
    return report


def main(cfg: Config, subset: int | None = None) -> dict:
    log = stage_logger(cfg, "s03_embed")
    if subset:
        return subset_check(cfg, subset, log)
    studies = load_all_studies(cfg)
    views = _view_table(studies)
    v, t, info = _raw_embeddings(cfg, studies, views, log)
    study_img = aggregate_study_embeddings(v, views["uid"], studies["uid"], views["projection"])
    text = l2_normalize(t)
    pos = {u: i for i, u in enumerate(studies["uid"])}
    for split in SPLITS:
        uids = split_uids(cfg, split)
        rows = [pos[u] for u in uids]
        save_embeddings(cfg, split, uids, study_img[rows], text[rows])

    # Descriptive near-duplicate image check, train vs val only (train vs test after freezing).
    tr = study_img[[pos[u] for u in split_uids(cfg, "train")]]
    va = study_img[[pos[u] for u in split_uids(cfg, "val")]]
    thr = float(cfg["data"]["near_duplicate_cosine"])
    max_sim = (va @ tr.T).max(axis=1)
    info["val_studies_with_near_duplicate_train_image"] = int((max_sim > thr).sum())
    info["near_duplicate_threshold"] = thr
    info["n_views"] = int(len(views))
    save_json(info, results(cfg, "embedding_info.json"))
    log.info("Embeddings saved per split (%s)", info)
    return info


if __name__ == "__main__":
    args = _common.parse_args(__doc__, lambda p: p.add_argument("--subset", type=int, default=None, help="GPU sanity check on N studies"))
    main(_common.setup(args), args.subset)
