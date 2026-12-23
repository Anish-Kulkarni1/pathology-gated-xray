"""Modular retrieval API over a TRAIN-only report library.

Designs:
  * ``image_to_text``  - study image embedding vs report text embeddings (BiomedCLIP shared space)
  * ``image_to_image`` - study image embedding vs train study image embeddings; returns that study's report
  * ``fused``          - lambda * z(sim_i2t) + (1 - lambda) * z(sim_i2i), z-scored per query over the library
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.integrity import DataIntegrityError, check_library_train_only
from src.retrieval.index import CosineIndex
from src.utils.compat import zip_strict


@dataclass
class Library:
    uids: list[str]
    report_text: list[str]
    states: np.ndarray       # (m, L) label-state codes from the labeler
    text_emb: np.ndarray     # (m, d)
    image_emb: np.ndarray    # (m, d) study-level

    def __post_init__(self) -> None:
        m = len(self.uids)
        for name in ("report_text", "states", "text_emb", "image_emb"):
            if len(getattr(self, name)) != m:
                raise ValueError(f"library field {name} has {len(getattr(self, name))} rows, expected {m}")


@dataclass
class Candidate:
    library_idx: int
    uid: str
    report_text: str
    states: np.ndarray
    sim: float
    rank: int


def _zscore_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    return np.where(sd > eps, (x - mu) / np.where(sd > eps, sd, 1.0), 0.0)


class Retriever:
    DESIGNS = ("image_to_text", "image_to_image", "fused")

    def __init__(self, library: Library, design: str, *, train_uids: list[str], held_out_uids: list[str] = (),
                 fused_lambda: float = 0.5) -> None:
        """``train_uids`` is required: the library is checked against it before any index is built."""
        if design not in self.DESIGNS:
            raise ValueError(f"unknown retrieval design {design}")
        check_library_train_only(library.uids, train_uids, held_out_uids)
        self.library, self.design, self.fused_lambda = library, design, fused_lambda
        self._n_train, self._held_out = len(set(train_uids)), set(held_out_uids)
        self.text_index = CosineIndex(library.text_emb) if design in ("image_to_text", "fused") else None
        self.image_index = CosineIndex(library.image_emb) if design in ("image_to_image", "fused") else None
        for idx in (self.text_index, self.image_index):
            if idx is not None and idx.index.ntotal != len(library.uids):
                raise DataIntegrityError(f"FAISS index holds {idx.index.ntotal} vectors, library has {len(library.uids)}")

    def audit(self) -> dict:
        """Aggregate record that the FAISS index(es) hold exactly the TRAIN library (no uids)."""
        lib_uids = set(self.library.uids)
        return {
            "design": self.design,
            "library_size": len(self.library.uids),
            "n_train_split": self._n_train,
            "library_equals_train_split": len(lib_uids) == self._n_train,
            "faiss_ntotal_text": None if self.text_index is None else int(self.text_index.index.ntotal),
            "faiss_ntotal_image": None if self.image_index is None else int(self.image_index.index.ntotal),
            "val_or_test_uids_in_library": len(lib_uids & self._held_out),
            "n_held_out_checked": len(self._held_out),
        }

    def similarity_matrix(self, query_image_emb: np.ndarray) -> np.ndarray:
        """Dense (n, m) retrieval score matrix for the configured design."""
        if self.design == "image_to_text":
            return self.text_index.full_similarity(query_image_emb)
        if self.design == "image_to_image":
            return self.image_index.full_similarity(query_image_emb)
        a = _zscore_rows(self.text_index.full_similarity(query_image_emb))
        b = _zscore_rows(self.image_index.full_similarity(query_image_emb))
        return self.fused_lambda * a + (1 - self.fused_lambda) * b

    def topk(self, query_image_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """(indices, scores), each (n, k), sorted by decreasing score (stable on ties)."""
        if self.design == "image_to_text":
            sims, idx = self.text_index.search(query_image_emb, k)
            return idx, sims
        if self.design == "image_to_image":
            sims, idx = self.image_index.search(query_image_emb, k)
            return idx, sims
        full = self.similarity_matrix(query_image_emb)
        idx = np.argsort(-full, axis=1, kind="stable")[:, :k]
        return idx, np.take_along_axis(full, idx, axis=1)

    def query(self, query_image_emb: np.ndarray, k: int) -> list[Candidate]:
        """Single-study convenience API returning ranked ``Candidate`` objects."""
        idx, sims = self.topk(np.atleast_2d(query_image_emb), k)
        lib = self.library
        return [Candidate(int(i), lib.uids[i], lib.report_text[i], lib.states[i], float(s), r) for r, (i, s) in enumerate(zip_strict(idx[0], sims[0]))]
