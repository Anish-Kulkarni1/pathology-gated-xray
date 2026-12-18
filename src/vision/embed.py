"""Batched, cached extraction of frozen BiomedCLIP embeddings (image views and report texts)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import load_json, save_csv, save_json, save_npy
from src.utils.logging import get_logger
from src.vision.aggregate_views import l2_normalize

log = get_logger(__name__)


def _batches(items: Sequence, size: int):
    for i in range(0, len(items), size):
        yield i, items[i:i + size]


def embed_image_files(encoder, paths: Sequence[str], batch_size: int) -> np.ndarray:
    from PIL import Image
    from tqdm import tqdm

    feats = []
    for _, chunk in tqdm(list(_batches(list(paths), batch_size)), desc="image batches"):
        images = []
        for p in chunk:
            with Image.open(p) as im:
                images.append(im.convert("RGB"))
        feats.append(encoder.encode_images(images))
    return l2_normalize(np.concatenate(feats, axis=0))


def embed_texts(encoder, texts: Sequence[str], batch_size: int) -> tuple[np.ndarray, dict]:
    from tqdm import tqdm

    feats = []
    for _, chunk in tqdm(list(_batches(list(texts), batch_size)), desc="text batches"):
        feats.append(encoder.encode_texts(list(chunk)))
    lengths = encoder.token_lengths(list(texts))
    info: dict = {}
    if lengths is not None:
        arr = np.asarray(lengths)
        info = {"n": int(len(arr)), "truncated": int((arr > encoder.context_length).sum()),
                "truncation_rate": float((arr > encoder.context_length).mean()), "max_tokens": int(arr.max()),
                "median_tokens": float(np.median(arr))}
    return l2_normalize(np.concatenate(feats, axis=0)), info


class EmbeddingCache:
    """Stores ``<name>.npy`` + ``<name>_index.csv`` + ``meta.json`` under one key directory."""

    def __init__(self, root: Path, key: str) -> None:
        self.dir = root / key
        self.dir.mkdir(parents=True, exist_ok=True)

    def has(self, name: str) -> bool:
        return (self.dir / f"{name}.npy").exists() and (self.dir / f"{name}_index.csv").exists()

    def save(self, name: str, emb: np.ndarray, index: pd.DataFrame, meta: dict | None = None) -> None:
        if len(index) != len(emb):
            raise ValueError(f"index rows ({len(index)}) != embeddings ({len(emb)})")
        save_npy(emb.astype(np.float32), self.dir / f"{name}.npy")
        save_csv(index, self.dir / f"{name}_index.csv")
        if meta is not None:
            existing = load_json(self.dir / "meta.json") if (self.dir / "meta.json").exists() else {}
            existing[name] = meta
            save_json(existing, self.dir / "meta.json")

    def load(self, name: str) -> tuple[np.ndarray, pd.DataFrame]:
        emb = np.load(self.dir / f"{name}.npy")
        index = pd.read_csv(self.dir / f"{name}_index.csv", dtype={"uid": str, "filename": str})
        return emb, index
