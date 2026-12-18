"""Stage 4: uncertainty triggers.

Phrases such as "cannot be excluded" contain negation words; they are matched first, marked as
uncertainty, and their character spans block negation triggers. Following the CheXpert labeler
convention, "likely" is treated as uncertain.
"""

from __future__ import annotations

import re

# Bidirectional uncertainty phrases that contain negation words (checked before negation).
UNC_PHRASES = [
    r"\bcan\s*not\s+(?:be\s+)?(?:excluded|exclude|ruled\s+out|rule\s+out)\b",
    r"\bcan't\s+(?:be\s+)?(?:excluded|ruled\s+out)\b",
    r"\b(?:is\s+|are\s+)?not\s+(?:be\s+)?(?:excluded|ruled\s+out)\b",
    r"\bnot\s+entirely\s+(?:excluded|clear)\b",
]
UNC_PRE = [
    r"\bmay\b", r"\bmight\b", r"\bpossible\b", r"\bpossibly\b", r"\bprobable\b", r"\bprobably\b", r"\blikely\b",
    r"\bquestionable\b", r"\bquestion\s+of\b", r"\bsuspicious\s+for\b", r"\bsuspect(?:ed)?\b", r"\bsuggest(?:s|ed|ing|ive)?\b",
    r"\bconcern(?:ing)?\s+for\b", r"\bcould\s+(?:represent|be|reflect|indicate)\b", r"\bdifferential\b", r"\bconsider(?:ed)?\b",
    r"\bequivocal\b", r"\bindeterminate\b", r"\bversus\b", r"\bvs\b", r"\bpresumably\b", r"\bpresumed\b", r"\b(?:cannot|can\s+not)\s+distinguish\b",
    r"\bmay\s+represent\b", r"\bpotential(?:ly)?\b", r"\buncertain\b", r"\bsubtle\b(?=\s+(?:increased\s+)?(?:opacity|density))",
]
UNC_POST = [
    r"\b(?:is|are)\s+(?:possible|likely|suspected|questioned|favored|not\s+excluded)\b", r"\bversus\b", r"\bvs\b",
    r"\bis\s+(?:a\s+)?consideration\b", r"\bcan\s*not\s+be\s+(?:excluded|ruled\s+out)\b",
]

UNC_PHRASES_RE = [re.compile(p) for p in UNC_PHRASES]
UNC_PRE_RE = [re.compile(p) for p in UNC_PRE]
UNC_POST_RE = [re.compile(p) for p in UNC_POST]
