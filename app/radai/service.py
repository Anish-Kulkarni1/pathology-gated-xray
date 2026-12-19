"""Application service layer: the only bridge between RAD-AI's pages and the research code.

Nothing here changes the method. It validates uploads, calls the existing frozen encoder
(``inference.encode_study``), the verified classifier, the pipeline's retrieval and gating
(``retrieval_demo.DemoEngine`` → ``src.retrieval``), and turns their outputs into plain data the
pages can render: signal levels, per-candidate agreement and the reasons behind each decision.
Every value is derived from those outputs; nothing is estimated or invented.

Streamlit is not imported, so this module is unit-tested directly.
"""

from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field

import numpy as np

from . import inference
from .cases import Case, View
from .retrieval_demo import CandidateView, DemoResult

MAX_VIEWS = 4
MIN_SIDE = 128
MAX_BYTES = 50 * 1024 * 1024
FORMATS = {"PNG", "JPEG"}


# --- uploads ------------------------------------------------------------------------------------------
class ImageRejected(ValueError):
    pass


def validate_image(name: str, data: bytes, existing: list[dict]) -> dict:
    """Return a view record for a usable PNG/JPEG, or raise ImageRejected with a user-facing reason."""
    from PIL import Image, UnidentifiedImageError

    if len(existing) >= MAX_VIEWS:
        raise ImageRejected(f"{name}: a study can hold at most {MAX_VIEWS} views.")
    if not data:
        raise ImageRejected(f"{name}: the file is empty.")
    if len(data) > MAX_BYTES:
        raise ImageRejected(f"{name}: larger than {MAX_BYTES // 2**20} MB.")
    try:
        im = Image.open(io.BytesIO(data))
        fmt = im.format
        im.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageRejected(f"{name}: not a readable image ({type(e).__name__}). Use PNG or JPEG.") from e
    if fmt not in FORMATS:
        raise ImageRejected(f"{name}: {fmt or 'unknown'} format is not supported. Use PNG or JPEG.")
    w, h = im.size
    if min(w, h) < MIN_SIDE:
        raise ImageRejected(f"{name}: {w}×{h} px is too small (at least {MIN_SIDE} px per side).")
    sha = hashlib.sha1(data).hexdigest()
    if any(v["sha"] == sha for v in existing):
        raise ImageRejected(f"{name}: this image is already in the study.")
    proj = "Lateral" if any(v["projection"] == "Frontal" for v in existing) else "Frontal"
    return {"name": name, "data": data, "sha": sha, "w": w, "h": h, "mode": im.mode, "format": fmt, "projection": proj}


# --- analysis -------------------------------------------------------------------------------------------
def analyse(paths, classifier, views: list[dict], neighbours: tuple[np.ndarray, np.ndarray | None] | None = None,
            encode=inference.encode_study) -> Case:
    """Frozen BiomedCLIP (pipeline preprocessing + view aggregation) → verified classifier → a live Case."""
    if not views:
        raise ImageRejected("Add at least one image.")
    t0 = time.time()
    enc = encode(paths, [(v["data"], v["name"], v["projection"]) for v in views])
    t1 = time.time()
    probs = classifier.predict_proba(enc.study_emb[None, :])[0]
    nb = inference.neighbour_check(enc.study_emb, *neighbours) if neighbours is not None else None
    return Case(kind="live", title="Uploaded study", emb=enc.study_emb, probs=probs,
                views=[View(v["name"], v["projection"], data=v["data"]) for v in views],
                meta={**enc.meta, "encode_s": t1 - t0, "total_s": time.time() - t0,
                      "nearest": nb.top1 if nb else None, "in_range": nb.in_range if nb else None,
                      "q01": nb.reference_q01 if nb else None})


# --- predictions ----------------------------------------------------------------------------------------
@dataclass
class Signal:
    label: str
    p: float | None          # None = no classifier for this label
    level: str               # likely | uncertain | unlikely | not_assessed
    gate: bool               # used by the pathology gate


def signals(probs: dict[str, float], active: set[str], tau_pos: float, tau_abn: float) -> list[Signal]:
    """Classify each probability against the frozen gate thresholds; sorted high → low, unassessed last."""
    out = []
    for lab, p in probs.items():
        if p is None or np.isnan(p):
            out.append(Signal(lab, None, "not_assessed", False))
            continue
        level = "likely" if p > tau_abn else "unlikely" if p < tau_pos else "uncertain"
        out.append(Signal(lab, float(p), level, lab in active))
    return sorted(out, key=lambda s: (s.p is None, -(s.p or 0.0)))


# --- candidate assessment -------------------------------------------------------------------------------
@dataclass
class Assessment:
    candidate: CandidateView
    status: str                                  # selected | rejected | not_reached | accepted
    normal: bool                                 # the report describes a normal study
    agree: list[tuple[str, float]] = field(default_factory=list)       # asserted + image supports (p ≥ τ_pos)
    contradict: list[tuple[str, float]] = field(default_factory=list)  # asserted + image does not (rule 1)
    unchecked: list[str] = field(default_factory=list)                 # asserted, no validated classifier
    uncertain: list[str] = field(default_factory=list)                 # mentioned as uncertain in the report
    reasons: list[str] = field(default_factory=list)                   # plain-text rejection reasons

    @property
    def findings(self) -> list[str]:
        return [x for x, _ in self.agree] + [x for x, _ in self.contradict] + self.unchecked


def assess(res: DemoResult, j: int, active: set[str]) -> Assessment:
    c = res.candidates[j]
    chosen = res.chosen["C2"]
    status = ("selected" if j == chosen else "rejected" if c.rejected and (chosen < 0 or j < chosen)
              else "not_reached" if chosen >= 0 and j > chosen else "accepted")
    a = Assessment(c, status, normal=c.states.get("No Finding") == "POS")
    r1 = dict(c.rule1)
    for lab, st in c.states.items():
        if lab == "No Finding":
            continue
        if st == "POS":
            if lab in r1:
                a.contradict.append((lab, r1[lab]))
            elif lab in active:
                a.agree.append((lab, res.probs[lab]))
            else:
                a.unchecked.append(lab)
        elif st == "UNC":
            a.uncertain.append(lab)
    s = res.settings
    a.reasons = [f"states {lab}, but the image probability is {p:.2f} (below the {s.tau_pos} threshold)" for lab, p in c.rule1]
    if c.rule2:
        a.reasons.append(f"describes a normal study, but the image shows {c.rule2[0]} at {c.rule2[1]:.2f} "
                         f"(above the {s.tau_abn} threshold)")
    return a


@dataclass
class Decision:
    verdict: str                 # accepted | reselected | abstained
    naive: Assessment
    gated: Assessment | None
    rejected: list[Assessment]   # candidates the gate rejected before deciding
    headline: str
    summary: str


def decide(res: DemoResult, active: set[str]) -> Decision:
    """Summarise naive vs gated outcomes; every sentence is derived from the gate's own masks."""
    allc = [assess(res, j, active) for j in range(len(res.candidates))]
    naive = allc[res.chosen["C1"]]
    j = res.chosen["C2"]
    gated = allc[j] if j >= 0 else None
    rejected = [a for a in allc if a.status == "rejected"]
    if gated is None:
        verdict, headline = "abstained", "No report returned"
        what = ("The retrieved report contradicts" if len(res.candidates) == 1
                else f"All {len(res.candidates)} retrieved reports contradict")
        summary = f"{what} the image's pathology profile, so the system abstains instead of returning a report with unsupported findings."
    elif j == res.chosen["C1"]:
        verdict, headline = "accepted", "Top report accepted"
        summary = ("The most similar historical report passed the pathology gate: none of its checkable findings "
                   "contradicts the image.")
    else:
        verdict, headline = "reselected", f"Rank {gated.candidate.rank} report selected"
        summary = (f"The most similar report was rejected; the gate moved down the list and selected rank "
                   f"{gated.candidate.rank}, the first report consistent with the image.")
    return Decision(verdict, naive, gated, rejected, headline, summary)
