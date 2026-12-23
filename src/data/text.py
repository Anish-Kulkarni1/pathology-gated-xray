"""Canonical report text construction.

The canonical text keeps the dataset's ``XXXX`` de-identification tokens unchanged; they are masked
only inside NLP preprocessing (``src.nlp.preprocess``).
"""

from __future__ import annotations

import re

import pandas as pd

DEID_PATTERN = re.compile(r"\bX{2,}\b")
_WS = re.compile(r"\s+")


def _clean_field(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return _WS.sub(" ", str(value)).strip()


def canonical_report(findings: object, impression: object) -> str:
    """Findings + impression, whitespace-normalised, de-identification tokens preserved."""
    parts = [p for p in (_clean_field(findings), _clean_field(impression)) if p]
    text = " ".join(parts)
    return text


def normalised_for_dedup(text: str) -> str:
    """Lower-cased, punctuation-stripped form used only for exact-duplicate checks."""
    return _WS.sub(" ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def count_deid_tokens(text: str) -> int:
    return len(DEID_PATTERN.findall(text or ""))
