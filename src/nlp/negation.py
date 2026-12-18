"""Stage 3: NegEx-style negation triggers and scope handling (shared with uncertainty detection)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.nlp.sentences import Token, char_span_to_tokens

# Pre-mention negation triggers ("no X", "without X").
NEG_PRE = [
    r"\bno\b", r"\bnot\b", r"\bwithout\b", r"\bnegative\s+for\b", r"\bfree\s+of\b", r"\babsence\s+of\b",
    r"\bno\s+(?:evidence|signs?|findings?)\s+of\b", r"\b(?:resolution|resolved)\s+of\b", r"\bruled?\s+out\b",
    r"\bnor\b", r"\bclear\s+of\b", r"\bdenies\b",
]
# Post-mention negation triggers ("X is not seen").
NEG_POST = [
    r"\b(?:is|are|was|were)\s+not\s+(?:seen|identified|present|visualized|appreciated|evident|demonstrated|noted)\b",
    r"\bnot\s+(?:seen|identified|present|visualized|appreciated|evident|demonstrated|noted)\b",
    r"\b(?:has|have)\s+(?:resolved|cleared)\b", r"\bresolved\b", r"\b(?:is|are)\s+absent\b", r"\babsent\b",
    r"\b(?:is|are)\s+negative\b",
]
# Pseudo-negations: phrases containing negation words that do NOT negate the finding.
PSEUDO_NEG = [
    r"\bno\s+(?:significant\s+|interval\s+|other\s+|appreciable\s+)?(?:change|changes|increase|decrease|progression|worsening)\b",
    r"\bnot\s+(?:significantly\s+)?(?:changed|increased|decreased)\b", r"\bwithout\s+(?:significant\s+|interval\s+)?change\b",
    r"\bnot\s+only\b", r"\bno\s+longer\s+(?:enlarged)?\b(?=\s+(?:as\s+)?(?:large|prominent))",
]
# Scope terminators: a trigger does not reach across these tokens.
TERMINATOR_WORDS = {"but", "however", "although", "though", "except", "whereas", "while", "yet", "aside", "apart", "otherwise", "which", "who"}
TERMINATOR_PUNCT = {";", ":"}
_CLAUSE_START = re.compile(r"\bthere\s+(?:is|are|was|were|has|have)\b")

_compile = lambda pats: [re.compile(p) for p in pats]  # noqa: E731
NEG_PRE_RE, NEG_POST_RE, PSEUDO_NEG_RE = _compile(NEG_PRE), _compile(NEG_POST), _compile(PSEUDO_NEG)


@dataclass(frozen=True)
class Trigger:
    kind: str  # "neg_pre" | "neg_post" | "unc_pre" | "unc_post" | "unc_phrase"
    text: str
    ts: int  # token span [ts, te)
    te: int


def find_spans(patterns: list[re.Pattern[str]], sentence: str) -> list[tuple[int, int, str]]:
    return [(m.start(), m.end(), m.group(0)) for p in patterns for m in p.finditer(sentence)]


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def find_triggers(
    sentence: str, tokens: list[Token], patterns: list[re.Pattern[str]], kind: str, blocked: list[tuple[int, int]]
) -> list[Trigger]:
    """Find trigger matches, excluding any that overlap a ``blocked`` character span."""
    out = []
    for s, e, text in find_spans(patterns, sentence):
        if any(_overlaps((s, e), b) for b in blocked):
            continue
        ts, te = char_span_to_tokens(tokens, s, e)
        out.append(Trigger(kind, text, ts, te))
    return out


# A comma (or "and") followed by one of these words is treated as the start of a new clause.
_NEW_CLAUSE_AFTER = {"the", "there", "heart", "lungs", "lung", "this", "these", "it", "which"}


def terminator_positions(sentence: str, tokens: list[Token]) -> set[int]:
    pos = {i for i, t in enumerate(tokens) if t.text in TERMINATOR_WORDS or t.text in TERMINATOR_PUNCT}
    for i, t in enumerate(tokens[:-1]):
        if t.text in {",", "and"} and tokens[i + 1].text in _NEW_CLAUSE_AFTER:
            pos.add(i)
    for m in _CLAUSE_START.finditer(sentence):
        pos.add(char_span_to_tokens(tokens, m.start(), m.end())[0])
    return pos


def in_scope(trigger: Trigger, ms: int, me: int, terminators: set[int], window: int) -> bool:
    """Whether ``trigger`` governs the mention at token span ``[ms, me)``.

    Pre triggers must precede the mention within ``window`` tokens with no terminator in between;
    post triggers must follow it likewise. Any trigger lying inside the mention span applies
    (e.g. "heart is not enlarged").
    """
    if trigger.ts >= ms and trigger.te <= me:
        return True
    if trigger.kind.endswith("_pre"):
        if trigger.te <= ms and ms - trigger.te <= window:
            return not any(trigger.te <= t < ms for t in terminators)
        return False
    if trigger.kind.endswith("_post"):
        if trigger.ts >= me and trigger.ts - me <= window:
            return not any(me <= t < trigger.ts for t in terminators)
        return False
    # Bidirectional phrase (e.g. "cannot be excluded" may precede or follow).
    if trigger.te <= ms:
        return ms - trigger.te <= window and not any(trigger.te <= t < ms for t in terminators)
    if trigger.ts >= me:
        return trigger.ts - me <= window and not any(me <= t < trigger.ts for t in terminators)
    return False
