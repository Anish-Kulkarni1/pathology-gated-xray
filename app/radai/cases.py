"""Cases: the unit of work that ties the product pages together.

A case is either
* ``live`` — views uploaded on New Analysis, embedded by the frozen encoder and scored by the
  verified classifier in this session, or
* ``demo`` — a genuine VALIDATION study from the experiment: its cached BiomedCLIP study embedding,
  the classifier probabilities saved by the pipeline (``probs/val_probs.npy``) and its reference
  report. Nothing about a demo case is invented; it is precomputed, and labelled as such.

Retrieval for either kind always runs through the pipeline's own retrieval and gating code
(``retrieval_demo.DemoEngine`` → ``src.retrieval``). Test studies are never used as cases.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import streamlit as st

from .paths import Paths
from .retrieval_demo import DemoEngine, DemoResult, Settings

DEPTHS = {1: "Evaluated · K = 1", 5: "Extended · K = 5"}


@dataclass
class View:
    name: str
    projection: str
    data: bytes | None = None      # live uploads
    path: str | None = None        # demo images from the local private cache, if exported


@dataclass
class Case:
    kind: str                       # "live" | "demo"
    title: str
    emb: np.ndarray
    probs: np.ndarray
    views: list[View]
    val_uid: str | None = None
    depth: int = 1
    demo_type: str | None = None
    meta: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


def settings_for(eng: DemoEngine, depth: int) -> Settings:
    fz = eng.frozen_settings()
    if depth == fz.k:
        return fz
    return Settings(k=depth, tau_pos=fz.tau_pos, tau_abn=fz.tau_abn, alpha=fz.alpha, theta=fz.theta, frozen=False)


def run(eng: DemoEngine, case: Case, depth: int | None = None) -> DemoResult:
    return eng.run(case.emb, settings_for(eng, depth or case.depth), probs=case.probs, val_uid=case.val_uid)


# --- session state ---------------------------------------------------------------------------------
def current() -> Case | None:
    return st.session_state.get("rx_case")


def open_case(case: Case) -> None:
    st.session_state["rx_case"] = case
    hist = [c for c in st.session_state.get("rx_history", []) if c.id != case.id]
    st.session_state["rx_history"] = [case, *hist][:25]


def history() -> list[Case]:
    return st.session_state.get("rx_history", [])


# --- demo catalogue -----------------------------------------------------------------------------------
DEMO_TYPES = {
    "rerouted": ("Mismatch rejected, better report selected",
                 "Naive retrieval returns a report with unsupported findings; the gate rejects it and selects a compatible one."),
    "abstained": ("Mismatch rejected, system abstains",
                  "The nearest report contradicts the image profile; with the evaluated configuration the gate returns no report."),
    "accepted": ("Compatible report accepted",
                 "The nearest report agrees with the image profile and with the reference; the gate lets it through."),
}


def saved_val_probs(paths: Paths, eng: DemoEngine) -> np.ndarray:
    """Probabilities exactly as saved by the pipeline; falls back to the verified classifier's output."""
    p = paths.priv("probs", "val_probs.npy")
    if p.is_file():
        arr = np.load(p)
        if arr.shape == eng.val_probs.shape:
            return arr
    return eng.val_probs


def build_catalog(eng: DemoEngine, probs: np.ndarray, per_type: int = 4) -> list[dict]:
    """Pick genuine validation studies that illustrate each gate behaviour, deterministically."""
    fz = eng.frozen_settings()
    ext = settings_for(eng, 5)
    picks: dict[str, list[tuple[float, dict]]] = {k: [] for k in DEMO_TYPES}
    for i, uid in enumerate(eng.val_uids):
        r1 = eng.run(eng.val_emb[i], fz, probs=probs[i], val_uid=uid)
        naive = r1.outcome["C1"]
        n_uns = len(naive["unsupported"])
        top = r1.candidates[0]
        if r1.chosen["C2"] < 0 and n_uns > 0:
            score = len(naive["contradicted"]) * 2 + n_uns + top.sim
            picks["abstained"].append((score, {"uid": uid, "type": "abstained", "depth": 1, "naive_unsupported": naive["unsupported"],
                                                 "naive_uid": top.uid}))
            r5 = eng.run(eng.val_emb[i], ext, probs=probs[i], val_uid=uid)
            g = r5.outcome["C2"]
            if not g["abstained"] and r5.chosen["C2"] > 0 and len(g["unsupported"]) < n_uns and r5.chosen["C1"] == 0:
                score = (n_uns - len(g["unsupported"])) * 3 + len(naive["contradicted"]) * 2 - r5.chosen["C2"] * 0.1
                picks["rerouted"].append((score, {"uid": uid, "type": "rerouted", "depth": 5, "naive_unsupported": naive["unsupported"],
                                                    "naive_uid": top.uid}))
        elif r1.chosen["C2"] == 0 and n_uns == 0 and naive["supported"]:
            score = len(naive["supported"]) + top.sim
            picks["accepted"].append((score, {"uid": uid, "type": "accepted", "depth": 1, "naive_unsupported": [],
                                                 "naive_uid": top.uid}))
    out, used_uid, used_naive = [], set(), set()
    for t in ("rerouted", "abstained", "accepted"):
        n = 0
        for _, d in sorted(picks[t], key=lambda x: (-x[0], x[1]["uid"])):
            if n == per_type:
                break
            if d["uid"] in used_uid or d["naive_uid"] in used_naive:   # variety: distinct studies and naive reports
                continue
            used_uid.add(d["uid"])
            used_naive.add(d["naive_uid"])
            d["title"], d["blurb"] = DEMO_TYPES[t]
            out.append(d)
            n += 1
    return out


def demo_case(eng: DemoEngine, probs: np.ndarray, item: dict, views: list[View]) -> Case:
    i = eng.val_uids.index(item["uid"])
    return Case(kind="demo", title=f"Validation study {item['uid']}", emb=eng.val_emb[i], probs=probs[i], views=views,
                val_uid=item["uid"], depth=item["depth"], demo_type=item["type"])
