"""Rule-based CheXpert-14 report labeler (stages 0-5).

Pipeline per report:
  0. preprocess: lower-case, mask ``XXXX`` -> ``[deid]`` (canonical text untouched)
  1. sentence split + tokenise
  2. mention matching (``vocab.MENTION_PATTERNS``) + borderline-uncertain mentions
  3. negation triggers with NegEx-style scope, pseudo-negation filtering
  4. uncertainty triggers ("cannot be excluded" phrases take precedence over negation)
  5. sentence-level states -> report-level aggregation (POS > UNC > NEG; else UNM),
     conservative label-specific normal phrases, No Finding derivation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.data.schema import LABEL_INDEX, LABELS, NEG, NO_FINDING, NUM_LABELS, PATHOLOGY_MASK, POS, UNC, UNM, state_name
from src.nlp import negation as ng
from src.nlp import uncertainty as un
from src.nlp import vocab
from src.nlp.sentences import DEID_TOKEN, char_span_to_tokens, preprocess, split_sentences, tokenize


@dataclass
class MentionTrace:
    sentence_idx: int
    label: str
    mention: str
    state: str
    rule: str
    trigger: str = ""
    deid_in_window: bool = False


@dataclass
class LabelResult:
    states: np.ndarray  # (NUM_LABELS,) float codes; NaN = UNM
    normal_statement: bool
    traces: list[MentionTrace] = field(default_factory=list)

    def as_dict(self) -> dict[str, str]:
        return {lab: state_name(self.states[i]) for i, lab in enumerate(LABELS)}


class RuleBasedLabeler:
    """Deterministic labeler; a pure function of report text."""

    def __init__(self, window: int = 10) -> None:
        self.window = window

    # -- sentence level ------------------------------------------------------------------------
    def label_sentence(self, sentence: str, sent_idx: int) -> tuple[list[tuple[str, float]], bool, list[MentionTrace]]:
        tokens = tokenize(sentence)
        terminators = ng.terminator_positions(sentence, tokens)

        unc_phrase_spans = [(s, e) for s, e, _ in ng.find_spans(un.UNC_PHRASES_RE, sentence)]
        pseudo_spans = [(s, e) for s, e, _ in ng.find_spans(ng.PSEUDO_NEG_RE, sentence)]
        blocked = unc_phrase_spans + pseudo_spans
        triggers = (
            ng.find_triggers(sentence, tokens, un.UNC_PHRASES_RE, "unc_phrase", [])
            + ng.find_triggers(sentence, tokens, ng.NEG_PRE_RE, "neg_pre", blocked)
            + ng.find_triggers(sentence, tokens, ng.NEG_POST_RE, "neg_post", blocked)
            + ng.find_triggers(sentence, tokens, un.UNC_PRE_RE, "unc_pre", unc_phrase_spans)
            + ng.find_triggers(sentence, tokens, un.UNC_POST_RE, "unc_post", unc_phrase_spans)
        )
        deid_positions = {i for i, t in enumerate(tokens) if t.text == DEID_TOKEN}

        out: list[tuple[str, float]] = []
        traces: list[MentionTrace] = []

        def _record(label: str, state: float, mention: str, rule: str, trig: str, ms: int, me: int) -> None:
            lo, hi = max(0, ms - self.window), me + self.window
            deid = any(lo <= p < hi for p in deid_positions)
            out.append((label, state))
            traces.append(MentionTrace(sent_idx, label, mention, state_name(state), rule, trig, deid))

        for label, patterns in vocab.UNCERTAIN_MENTION_PATTERNS.items():
            for pat in patterns:
                for m in pat.finditer(sentence):
                    ms, me = char_span_to_tokens(tokens, m.start(), m.end())
                    _record(label, UNC, m.group(0), "borderline_mention", "", ms, me)

        for label, patterns in vocab.MENTION_PATTERNS.items():
            for pat in patterns:
                for m in pat.finditer(sentence):
                    ms, me = char_span_to_tokens(tokens, m.start(), m.end())
                    governing = [t for t in triggers if ng.in_scope(t, ms, me, terminators, self.window)]
                    kinds = {t.kind for t in governing}
                    if "unc_phrase" in kinds:
                        state, rule = UNC, "uncertainty_phrase"
                    elif kinds & {"neg_pre", "neg_post"}:
                        state, rule = NEG, "negation"
                    elif kinds & {"unc_pre", "unc_post"}:
                        state, rule = UNC, "uncertainty"
                    else:
                        state, rule = POS, "mention"
                    trig = "; ".join(t.text for t in governing)
                    _record(label, state, m.group(0), rule, trig, ms, me)

        if not vocab.normal_blocked(sentence):
            for pat, assignment in vocab.NORMAL_PHRASES:
                for m in pat.finditer(sentence):
                    ms, me = char_span_to_tokens(tokens, m.start(), m.end())
                    for label in assignment:  # all assignments are NEG by construction
                        _record(label, NEG, m.group(0), "normal_phrase", "", ms, me)
        generic_normal = any(p.search(sentence) for p in vocab.GENERIC_NORMAL)
        return out, generic_normal, traces

    # -- report level --------------------------------------------------------------------------
    def label_report(self, text: str) -> LabelResult:
        sentences = split_sentences(preprocess(text))
        per_label: dict[str, list[float]] = {lab: [] for lab in LABELS}
        normal_statement = False
        traces: list[MentionTrace] = []
        for i, sent in enumerate(sentences):
            found, generic, tr = self.label_sentence(sent, i)
            normal_statement |= generic
            traces.extend(tr)
            for label, state in found:
                per_label[label].append(state)
        states = aggregate_states(per_label, normal_statement)
        return LabelResult(states=states, normal_statement=normal_statement, traces=traces)

    def label_many(self, texts: list[str]) -> tuple[np.ndarray, list[LabelResult]]:
        results = [self.label_report(t) for t in texts]
        return np.stack([r.states for r in results]) if results else np.zeros((0, NUM_LABELS)), results


def aggregate_states(per_label: dict[str, list[float]], normal_statement: bool) -> np.ndarray:
    """Report-level aggregation: POS > UNC > NEG, unmentioned -> UNM; then derive No Finding.

    No Finding = POS if no pathology (Support Devices excluded) is POS/UNC AND the report contains at
    least one explicit NEG or a generic normal statement; NEG if any pathology is POS/UNC; else UNM.
    """
    states = np.full(NUM_LABELS, UNM)
    for label, vals in per_label.items():
        if label == "No Finding" or not vals:
            continue
        if POS in vals:
            states[LABEL_INDEX[label]] = POS
        elif UNC in vals:
            states[LABEL_INDEX[label]] = UNC
        else:
            states[LABEL_INDEX[label]] = NEG
    path = states[PATHOLOGY_MASK]
    path_filled = np.nan_to_num(path, nan=-9.0)
    any_abnormal = bool(np.any((path_filled == POS) | (path_filled == UNC)))
    any_negative = bool(np.any(np.nan_to_num(states, nan=-9.0) == NEG))
    if any_abnormal:
        states[NO_FINDING] = NEG
    elif any_negative or normal_statement:
        states[NO_FINDING] = POS
    else:
        states[NO_FINDING] = UNM
    return states
