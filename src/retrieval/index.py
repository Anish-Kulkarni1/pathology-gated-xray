"""Exact cosine-similarity search with FAISS ``IndexFlatIP`` on L2-normalised vectors.

For unit-norm vectors inner product equals cosine similarity. The library is small (a few thousand
TRAIN reports), so an exact flat index is both correct and fast; no approximate index is used.
"""

from __future__ import annotations

import numpy as np


class CosineIndex:
    def __init__(self, vectors: np.ndarray, norm_tol: float = 1e-3) -> None:
        import faiss

        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1)
        if not np.allclose(norms, 1.0, atol=norm_tol):
            raise ValueError(f"index vectors must be L2-normalised (norm range {norms.min():.4f}-{norms.max():.4f})")
        self.dim = vecs.shape[1]
        self.size = vecs.shape[0]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(vecs)

    def search(self, queries: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (similarities, indices), each (n_queries, k), sorted by decreasing similarity."""
        q = np.ascontiguousarray(queries, dtype=np.float32)
        if q.shape[1] != self.dim:
            raise ValueError(f"query dim {q.shape[1]} != index dim {self.dim}")
        k = min(k, self.size)
        sims, idx = self.index.search(q, k)
        return sims, idx

    def full_similarity(self, queries: np.ndarray) -> np.ndarray:
        """Dense (n_queries, size) cosine matrix, built from an exhaustive FAISS search."""
        sims, idx = self.search(queries, self.size)
        out = np.empty_like(sims)
        np.put_along_axis(out, idx, sims, axis=1)
        return out
