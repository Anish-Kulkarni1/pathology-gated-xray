"""Out-of-process BiomedCLIP image encoder used by the X-ray Analysis page.

Run as ``python -m app.radai.encoder_worker --out result.npz --model-id ... img1.png:Frontal ...``.

Why a separate process: PyTorch and FAISS each ship their own OpenMP runtime, and loading both into
one macOS process crashes. The dashboard process keeps FAISS; this worker loads only PyTorch.

It reuses the pipeline's own code: ``FrozenBiomedCLIP`` (frozen, eval, no_grad), the same PIL
``convert("RGB")`` loading as ``src/vision/embed.py``, and ``aggregate_study_embeddings`` (per-
projection mean of L2-normalised views, re-normalised, averaged, re-normalised).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("views", nargs="+", help="path:Projection pairs")
    a = ap.parse_args(argv)

    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo))
    import open_clip
    import torch
    from PIL import Image

    from src.vision.aggregate_views import aggregate_study_embeddings
    from src.vision.biomedclip import FrozenBiomedCLIP

    paths, projections = [], []
    for v in a.views:
        p, _, proj = v.rpartition(":")
        paths.append(p)
        projections.append(proj)

    enc = FrozenBiomedCLIP.load(a.model_id, a.device)
    frozen = (not enc.model.training) and not any(p.requires_grad for p in enc.model.parameters())
    images = []
    for p in paths:
        with Image.open(p) as im:
            images.append(im.convert("RGB"))
    view_emb = np.asarray(enc.encode_images(images), dtype=np.float32)
    study = aggregate_study_embeddings(view_emb, ["upload"] * len(paths), ["upload"], projections)
    meta = {
        "dim": int(view_emb.shape[1]), "n_views": len(paths), "projections": projections,
        "device": enc.device, "frozen_ok": bool(frozen), "model_id": a.model_id,
        "open_clip": open_clip.__version__, "torch": torch.__version__,
        "study_norm": float(np.linalg.norm(study[0])),
    }
    np.savez(a.out, view_emb=view_emb, study_emb=study.astype(np.float32), meta=json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
