"""Per-study retrieval walkthrough built on the pipeline's own retrieval and gating code.

Decisions come from ``src.retrieval`` (``Retriever``, ``hard_gate``, ``contradiction_score``,
``contradiction_select``, ``rerank_select``) applied to one study. This module only adds the
human-readable *reasons*, derived from the same rejection masks, so an explanation can never
disagree with the decision it explains (``tests/test_app.py`` checks this).

The demo queries VALIDATION studies (or an uploaded image). Test studies are not used here: the
test split stays behind the pipeline's sealed-split guard.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import artifacts as art
from .paths import Paths
from src.utils.compat import zip_strict


@dataclass
class Settings:
    k: int
    tau_pos: float
    tau_abn: float
    alpha: float
    theta: float | None
    frozen: bool


@dataclass
class CandidateView:
    rank: int
    uid: str
    sim: float
    states: dict[str, str]                 # label -> POS/NEG/UNC/UNM
    rule1: list[tuple[str, float]]         # (label, p) definite-positive claims the image does not support
    rule2: tuple[str, float] | None        # (most confident pathology, p) when a normal report meets a confident abnormality
    rejected: bool
    score_a: float                         # contradiction score S (lower = more consistent)
    score_terms: dict[str, float]          # per-label contributions to S
    score_b: float                         # rerank score
    report_text: str | None


@dataclass
class DemoResult:
    settings: Settings
    probs: dict[str, float]
    candidates: list[CandidateView]
    chosen: dict[str, int]                 # strategy -> candidate index, -1 = abstain
    reasons: dict[str, str]
    reference: dict | None = None          # for validation queries: states + report text
    outcome: dict[str, dict] = field(default_factory=dict)  # strategy -> unsupported / contradicted findings


class DemoEngine:
    def __init__(self, paths: Paths, classifier) -> None:
        import sys

        if str(paths.repo) not in sys.path:
            sys.path.insert(0, str(paths.repo))
        from src.data.schema import LABELS
        from src.retrieval.retriever import Library, Retriever

        st = art.private_status(paths)
        need = ("train_image_emb", "train_text_emb", "train_uids", "train_labels", "val_image_emb", "val_uids", "val_labels")
        if not st.has(*need):
            raise art.ArtifactMissing(next(st.missing[n] for n in need if n in st.missing), "retrieval library")
        self.labels = LABELS
        self.frozen = art.frozen_config(paths)
        self.train_uids = art.read_uids(st.present["train_uids"])
        self.val_uids = art.read_uids(st.present["val_uids"])
        tr = pd.read_parquet(st.present["train_labels"]).set_index("uid").loc[self.train_uids]
        va = pd.read_parquet(st.present["val_labels"]).set_index("uid").loc[self.val_uids]
        self.train_states = tr[LABELS].to_numpy(float)
        self.val_states = va[LABELS].to_numpy(float)
        self.val_emb = np.load(st.present["val_image_emb"])
        self.train_image_emb = np.load(st.present["train_image_emb"])
        texts: dict[str, str] = {}
        if st.has("studies"):
            df = pd.read_parquet(st.present["studies"], columns=["uid", "report_text"])
            texts = dict(zip_strict(df["uid"].astype(str), df["report_text"].astype(str)))  # keyed by study uid
        self.texts = texts
        lib = Library(
            uids=self.train_uids, report_text=[texts.get(u, "") for u in self.train_uids], states=self.train_states,
            text_emb=np.load(st.present["train_text_emb"]), image_emb=self.train_image_emb,
        )
        self.retriever = Retriever(lib, self.frozen["retrieval"]["design"], train_uids=self.train_uids,
                                   held_out_uids=self.val_uids, fused_lambda=self.frozen["retrieval"].get("fused_lambda") or 0.5)
        self.audit = self.retriever.audit()
        self.classifier = classifier
        self.val_probs = classifier.predict_proba(self.val_emb)
        self.active = np.array([lab in self.frozen["active_labels"] for lab in LABELS])
        self.weights = np.array([self.frozen["reliability_weights"].get(lab, 0.0) for lab in LABELS])
        g = self.frozen["gating"]
        self.unc_weight, self.normal_weight, self.eps = g["unc_weight"], g["normal_weight"], g.get("zscore_eps", 1e-8)

    # --- settings --------------------------------------------------------------------------------
    def frozen_settings(self) -> Settings:
        c = self.frozen["conditions"]
        return Settings(k=int(c["C2"]["params"]["k"]), tau_pos=float(c["C2"]["params"]["tau_pos"]),
                        tau_abn=float(c["C2"]["params"]["tau_abn"]), alpha=float(c["B"]["params"]["alpha"]),
                        theta=float(c["A"]["params"]["theta"]), frozen=True)

    def frozen_c2_abstentions(self) -> list[str]:
        """Validation uids on which the frozen C2 gate abstains (all candidates rejected)."""
        from src.retrieval.gating import hard_gate

        s = self.frozen_settings()
        idx, _ = self.retriever.topk(self.val_emb, s.k)
        sel = hard_gate(self.train_states[idx], self.val_probs, self.active, s.tau_pos, s.tau_abn)
        return [u for u, c in zip_strict(self.val_uids, sel.choice) if c < 0]

    # --- one query ---------------------------------------------------------------------------------
    def run(self, query_emb: np.ndarray, settings: Settings, probs: np.ndarray | None = None, val_uid: str | None = None) -> DemoResult:
        from src.data.schema import FINDING_MASK, NO_FINDING, PATHOLOGY_MASK, POS, state_name
        from src.retrieval.gating import contradiction_score, contradiction_select, hard_gate, naive_top1, rerank_select

        q = np.asarray(query_emb, dtype=np.float32).reshape(1, -1)
        p = (self.classifier.predict_proba(q) if probs is None else np.asarray(probs).reshape(1, -1)).astype(float)
        idx, sims = self.retriever.topk(q, settings.k)
        states = self.train_states[idx]                                   # (1, K, L)
        c1 = naive_top1(sims)
        c2 = hard_gate(states, p, self.active, settings.tau_pos, settings.tau_abn)
        S = contradiction_score(states, p, self.active, self.weights, self.unc_weight, self.normal_weight)
        a = contradiction_select(S, settings.theta)
        b = rerank_select(sims, S, settings.alpha, self.eps)

        use = self.active & FINDING_MASK
        path = self.active & PATHOLOGY_MASK
        pz = np.nan_to_num(p[0], nan=0.0)
        top_path = int(np.argmax(np.where(path, pz, -1))) if path.any() else None
        w = np.where(use, self.weights, 0.0)
        cands = []
        for j in range(settings.k):
            row = states[0, j]
            r1 = [(self.labels[c], float(p[0, c])) for c in range(len(self.labels))
                  if use[c] and row[c] == POS and np.nan_to_num(p[0, c], nan=1.0) < settings.tau_pos]
            r2 = (self.labels[top_path], float(pz[top_path])) if (c2.extra["rule2_rejections"][0, j] and top_path is not None) else None
            terms = {}
            for c in range(len(self.labels)):
                if w[c] == 0 or np.isnan(row[c]):
                    continue
                pc = pz[c]
                v = (1 - pc) if row[c] == POS else self.unc_weight * (1 - pc) if row[c] == -1 else pc
                terms[self.labels[c]] = float(w[c] * v)
            if row[NO_FINDING] == POS and top_path is not None:
                terms["normal report vs. predicted abnormality"] = float(self.normal_weight * pz[top_path])
            uid = self.train_uids[idx[0, j]]
            cands.append(CandidateView(
                rank=j + 1, uid=uid, sim=float(sims[0, j]),
                states={lab: state_name(row[c]) for c, lab in enumerate(self.labels)},
                rule1=r1, rule2=r2, rejected=bool(c2.extra["rejected"][0, j]),
                score_a=float(S[0, j]), score_terms=terms, score_b=float(b.extra["combined"][0, j]),
                report_text=self.texts.get(uid) or None,
            ))
        res = DemoResult(
            settings=settings, probs={lab: float(p[0, c]) for c, lab in enumerate(self.labels)}, candidates=cands,
            chosen={"C1": int(c1.choice[0]), "C2": int(c2.choice[0]), "A": int(a.choice[0]), "B": int(b.choice[0])},
            reasons={"C1": "top-1 by similarity", "C2": str(c2.reason[0]), "A": str(a.reason[0]), "B": "max α·z(sim) − (1−α)·z(S)"},
        )
        if val_uid is not None:
            ref = self.val_states[self.val_uids.index(val_uid)]
            res.reference = {"uid": val_uid, "states": {lab: state_name(ref[c]) for c, lab in enumerate(self.labels)},
                             "report_text": self.texts.get(val_uid) or None}
            for strat, j in res.chosen.items():
                if j < 0:
                    res.outcome[strat] = {"abstained": True}
                    continue
                out = states[0, j]
                pos = [c for c in range(len(self.labels)) if FINDING_MASK[c] and out[c] == POS]
                res.outcome[strat] = {
                    "abstained": False,
                    "unsupported": [self.labels[c] for c in pos if np.isnan(ref[c]) or ref[c] == 0.0],
                    "contradicted": [self.labels[c] for c in pos if ref[c] == 0.0],
                    "supported": [self.labels[c] for c in pos if ref[c] == POS],
                }
        return res
