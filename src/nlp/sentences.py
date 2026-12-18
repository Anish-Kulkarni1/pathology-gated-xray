"""Stage 0-1: NLP preprocessing (de-identification masking), sentence splitting and tokenisation."""

from __future__ import annotations

import re
from dataclasses import dataclass

DEID_TOKEN = "[deid]"
_DEID = re.compile(r"\bX{2,}\b")
_ABBREVIATIONS = {"approx.": "approx", "e.g.": "eg", "i.e.": "ie", "dr.": "dr", "vs.": "vs", "no.": "number", "st.": "st"}
# Sentence boundary: . ! ? not between digits (protects "1.5 cm"), or a newline.
_BOUNDARY = re.compile(r"(?<!\d)[.!?](?!\d)|\n+")
_TOKEN = re.compile(r"\[deid\]|[a-z0-9]+(?:[-'][a-z0-9]+)*|[;:,]")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int


def preprocess(text: str) -> str:
    """Lower-case and mask ``XXXX`` de-identification tokens as ``[deid]`` (NLP working copy only)."""
    t = _DEID.sub(DEID_TOKEN, text or "").lower()
    for abbr, repl in _ABBREVIATIONS.items():
        t = t.replace(abbr, repl)
    return t


def split_sentences(text: str) -> list[str]:
    """Split preprocessed text into non-empty, stripped sentences."""
    return [s.strip() for s in _BOUNDARY.split(text) if s and s.strip()]


def tokenize(sentence: str) -> list[Token]:
    return [Token(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(sentence)]


def char_span_to_tokens(tokens: list[Token], start: int, end: int) -> tuple[int, int]:
    """Map a character span to a half-open token-index span ``[ts, te)`` (tokens overlapping the span)."""
    idx = [i for i, tok in enumerate(tokens) if tok.end > start and tok.start < end]
    if not idx:
        # Span falls between tokens (e.g. only punctuation): anchor at the next token.
        nxt = next((i for i, tok in enumerate(tokens) if tok.start >= end), len(tokens))
        return nxt, nxt
    return idx[0], idx[-1] + 1
