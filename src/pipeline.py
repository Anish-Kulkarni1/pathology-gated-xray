"""Shared helpers used by the experiment stages: cache layout, split-aware loading, library building."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import access
from src.data.integrity import DataIntegrityError, check_library_train_only
from src.data.schema import LABELS
from src.retrieval.retriever import Library
from src.utils.config import Config
from src.utils.io import save_npy, save_parquet, sha256_file
from src.utils.logging import get_logger

# ---------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------


def cache(cfg: Config) -> Path:
    return cfg.get_path("cache_dir")


def results(cfg: Config, *parts: str) -> Path:
    p = cfg.get_path("results_dir").joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def figures_dir(cfg: Config) -> Path:
    p = cfg.get_path("reports_dir") / "figures"
    p.mkdir(parents=True, exist_ok=True)
    return p


def private_dir(cfg: Config) -> Path:
    """Dataset-derived per-study outputs (gitignored; keep on Drive)."""
    p = cache(cfg) / "private_results"
    p.mkdir(parents=True, exist_ok=True)
    return p


def stage_logger(cfg: Config, name: str):
    return get_logger(name, cache(cfg) / "logs" / f"{cfg['run_name']}.log")


def studies_path(cfg: Config) -> Path:
    return cache(cfg) / "data" / "studies.parquet"


def model_path(cfg: Config) -> Path:
    return cache(cfg) / "models" / "classifier.pkl"


# ---------------------------------------------------------------------------------------------
# Splits & studies
# ---------------------------------------------------------------------------------------------


def split_uids(cfg: Config, split: str) -> list[str]:
    path = cache(cfg) / "splits" / f"{split}_uids.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run stage 01 (splits).")
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def held_out_uids(cfg: Config) -> list[str]:
    """Val + test uids (uid lists only; never labels or text), used to prove the library excludes them."""
    return split_uids(cfg, "val") + split_uids(cfg, "test")


def load_all_studies(cfg: Config) -> pd.DataFrame:
    """Full study table. Only for stages that legitimately process every split (01-03)."""
    return pd.read_parquet(studies_path(cfg))


def load_split_studies(cfg: Config, split: str, stage: str) -> pd.DataFrame:
    """Study rows for one split, in split-uid order. Test rows require the test_eval stage + frozen config."""
    if split == "test":
        if stage != access.TEST_STAGE:
            raise access.SealedSplitError(f"Stage '{stage}' may not read test study reports.")
        access.verify_frozen(cfg)
    df = load_all_studies(cfg).set_index("uid")
    return df.loc[split_uids(cfg, split)].reset_index()


# ---------------------------------------------------------------------------------------------
# Labels / embeddings / probabilities (through the SplitGuard)
# ---------------------------------------------------------------------------------------------


def save_labels(cfg: Config, split: str, uids: list[str], states: np.ndarray, normal: np.ndarray) -> None:
    df = pd.DataFrame(states, columns=LABELS)
    df.insert(0, "uid", uids)
    df["normal_statement"] = normal
    save_parquet(df, access.write_path(cfg, "labels", split, "labels.parquet"))


def load_labels(cfg: Config, split: str, stage: str) -> tuple[list[str], np.ndarray]:
    df = pd.read_parquet(access.read_path(cfg, "labels", split, "labels.parquet", stage))
    expected = split_uids(cfg, split)
    if df["uid"].tolist() != expected:
        raise ValueError(f"label rows for {split} are not aligned with the split uid list")
    return expected, df[LABELS].to_numpy(dtype=float)


def save_embeddings(cfg: Config, split: str, uids: list[str], image: np.ndarray, text: np.ndarray) -> None:
    save_npy(image, access.write_path(cfg, "emb", split, "image.npy"))
    save_npy(text, access.write_path(cfg, "emb", split, "text.npy"))
    access.write_path(cfg, "emb", split, "uids.txt").write_text("\n".join(uids))


def load_embeddings(cfg: Config, split: str, stage: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    img = np.load(access.read_path(cfg, "emb", split, "image.npy", stage))
    txt = np.load(access.read_path(cfg, "emb", split, "text.npy", stage))
    uids = access.read_path(cfg, "emb", split, "uids.txt", stage).read_text().splitlines()
    if uids != split_uids(cfg, split):
        raise ValueError(f"embedding rows for {split} are not aligned with the split uid list")
    return uids, img, txt


def save_model(cfg: Config, model) -> str:
    path = model_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(model, fh)
    return sha256_file(path)


def load_model(cfg: Config):
    with open(model_path(cfg), "rb") as fh:
        return pickle.load(fh)


def build_library(cfg: Config, stage: str) -> Library:
    """TRAIN-only retrieval library (uids, report text, labeler states, text & image embeddings)."""
    uids, states = load_labels(cfg, "train", stage)
    e_uids, img, txt = load_embeddings(cfg, "train", stage)
    studies = load_split_studies(cfg, "train", stage)
    assert e_uids == uids == studies["uid"].tolist()
    if uids != split_uids(cfg, "train"):
        raise DataIntegrityError("retrieval library does not match the TRAIN split uid list")
    check_library_train_only(uids, split_uids(cfg, "train"), held_out_uids(cfg))
    return Library(uids=uids, report_text=studies["report_text"].tolist(), states=states, text_emb=txt, image_emb=img)


def candidate_arrays(lib: Library, idx: np.ndarray, sims: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, K, L) candidate states and (n, K) sims for library indices ``idx``."""
    return lib.states[idx], sims


def selection_outputs(lib: Library, cand_idx: np.ndarray, choice: np.ndarray) -> tuple[np.ndarray, list[str | None], np.ndarray, np.ndarray]:
    """Map a selection (index into K per study, -1 = abstain) to (out_states, out_text, answered, library index)."""
    n = len(choice)
    answered = choice >= 0
    lib_idx = np.full(n, -1, dtype=int)
    lib_idx[answered] = cand_idx[np.arange(n)[answered], choice[answered]]
    out_states = np.full((n, lib.states.shape[1]), np.nan)
    out_states[answered] = lib.states[lib_idx[answered]]
    out_text = [lib.report_text[j] if j >= 0 else None for j in lib_idx]
    return out_states, out_text, answered, lib_idx


def fixed_outputs(lib: Library, lib_idx: np.ndarray) -> tuple[np.ndarray, list[str | None], np.ndarray]:
    """Outputs for baselines that pick a library report directly (always answered)."""
    return lib.states[lib_idx], [lib.report_text[j] for j in lib_idx], np.ones(len(lib_idx), dtype=bool)
