"""Live inference with the saved frozen models, enabled only after the artifacts are verified.

Verification is evidence-based, not presence-based:

* Classifier: the pickle's sha256 must equal ``hashes.classifier`` in the frozen config, AND the
  loaded model must reproduce the saved validation probabilities (``probs/val_probs.npy``) from
  the saved validation embeddings.
* Encoder: open_clip/torch importable, the model id equals the one in ``configs/default.yaml``,
  and at run time the worker reports a frozen model with the expected embedding dimension.
"""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import artifacts as art
from .paths import Paths

EXPECTED_DIM = 512


def _ensure_src(paths: Paths) -> None:
    if str(paths.repo) not in sys.path:
        sys.path.insert(0, str(paths.repo))


# --- classifier ----------------------------------------------------------------------------------
@dataclass
class ClassifierCheck:
    ok: bool
    sha256: str = ""
    sha_expected: str = ""
    reproduces_val_probs: bool | None = None
    max_abs_diff: float | None = None
    notes: list[str] = field(default_factory=list)


def load_classifier(paths: Paths):
    _ensure_src(paths)
    with open(art._need(paths.priv("models", "classifier.pkl"), "classifier"), "rb") as f, warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model = pickle.load(f)  # noqa: S301 - our own artifact, hash-checked before use
    version_warnings = sorted({str(x.message).split(".")[0] for x in w if "version" in str(x.message).lower()})
    return model, version_warnings


def verify_classifier(paths: Paths) -> tuple[object | None, ClassifierCheck]:
    status = art.private_status(paths)
    if not status.has("classifier"):
        return None, ClassifierCheck(False, notes=[f"classifier not found at {status.missing['classifier']}"])
    sha = art.sha256_file(status.present["classifier"])
    expected = art.frozen_config(paths).get("hashes", {}).get("classifier", "")
    chk = ClassifierCheck(False, sha256=sha, sha_expected=expected)
    if sha != expected:
        chk.notes.append("sha256 does not match the frozen configuration: refusing to use this classifier")
        return None, chk
    model, version_warnings = load_classifier(paths)
    if version_warnings:
        chk.notes.append("pickled with a different scikit-learn version; accepted only if it reproduces the saved probabilities")
    if status.has("val_image_emb", "val_probs"):
        x = np.load(status.present["val_image_emb"])
        saved = np.load(status.present["val_probs"])
        now = model.predict_proba(x)
        both = ~np.isnan(saved) & ~np.isnan(now)
        same_nan = bool((np.isnan(saved) == np.isnan(now)).all())
        diff = float(np.abs(now[both] - saved[both]).max()) if both.any() else float("inf")
        chk.max_abs_diff, chk.reproduces_val_probs = diff, same_nan and diff < 1e-6
        if not chk.reproduces_val_probs:
            chk.notes.append("loaded classifier does NOT reproduce the saved validation probabilities")
            return None, chk
    else:
        chk.notes.append("validation embeddings/probabilities absent: reproduction check skipped, hash check only")
    chk.ok = True
    return model, chk


# --- encoder -------------------------------------------------------------------------------------
@dataclass
class EncoderCheck:
    ok: bool
    model_id: str
    notes: list[str] = field(default_factory=list)


def check_encoder(paths: Paths) -> EncoderCheck:
    mid = art.model_id(paths)
    notes = []
    for mod in ("torch", "open_clip", "transformers"):
        if importlib.util.find_spec(mod) is None:
            notes.append(f"python package '{mod}' is not installed (pip install -r requirements.txt)")
    if "BiomedCLIP" not in mid:
        notes.append(f"configured model id {mid!r} is not BiomedCLIP")
    return EncoderCheck(not notes, mid, notes)


class EncoderError(RuntimeError):
    pass


@dataclass
class EncodedStudy:
    study_emb: np.ndarray   # (512,)
    view_emb: np.ndarray    # (n_views, 512) raw encoder output
    meta: dict


def encode_study(paths: Paths, views: list[tuple[bytes, str, str]], timeout: int = 900) -> EncodedStudy:
    """views: (image bytes, filename, 'Frontal'|'Lateral'). Runs BiomedCLIP in a child process."""
    if not views:
        raise EncoderError("no images supplied")
    with tempfile.TemporaryDirectory(prefix="radai_") as tmp:
        args = []
        for i, (data, name, proj) in enumerate(views):
            p = Path(tmp) / f"view{i}{Path(name).suffix.lower() or '.png'}"
            p.write_bytes(data)
            args.append(f"{p}:{proj}")
        out = Path(tmp) / "out.npz"
        env = {**os.environ, "PYTHONPATH": str(paths.repo)}
        cmd = [sys.executable, "-m", "app.radai.encoder_worker", "--out", str(out), "--model-id", art.model_id(paths), *args]
        try:
            proc = subprocess.run(cmd, cwd=paths.repo, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise EncoderError(f"encoder timed out after {timeout}s (first use downloads ~800 MB of weights)") from e
        if proc.returncode != 0 or not out.is_file():
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-12:])
            raise EncoderError(f"encoder process failed (exit {proc.returncode}):\n{tail}")
        z = np.load(out)
        meta = json.loads(str(z["meta"]))
        study = z["study_emb"][0]
        view = z["view_emb"]
    if meta["dim"] != EXPECTED_DIM or not meta["frozen_ok"]:
        raise EncoderError(f"encoder self-check failed: dim={meta['dim']} frozen={meta['frozen_ok']}")
    return EncodedStudy(study, view, meta)


# --- distribution check ----------------------------------------------------------------------------
@dataclass
class NeighbourCheck:
    top1: float                 # cosine to nearest TRAIN study
    reference_q01: float        # 1st percentile of the same statistic for validation studies
    reference_median: float
    in_range: bool


def neighbour_check(study_emb: np.ndarray, train_emb: np.ndarray, val_emb: np.ndarray | None) -> NeighbourCheck:
    top1 = float((train_emb @ study_emb).max())
    if val_emb is None:
        return NeighbourCheck(top1, float("nan"), float("nan"), True)
    ref = (val_emb @ train_emb.T).max(axis=1)
    q01, med = float(np.quantile(ref, 0.01)), float(np.median(ref))
    return NeighbourCheck(top1, q01, med, top1 >= q01)
