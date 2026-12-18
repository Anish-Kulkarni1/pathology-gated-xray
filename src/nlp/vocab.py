"""Stage 2 lexicon: disease mention patterns and conservative, label-specific normal-statement rules.

All patterns operate on preprocessed (lower-cased, ``[deid]``-masked) sentences.
"""

from __future__ import annotations

import re

# --- Mention patterns ---------------------------------------------------------------------------
# Each label maps to regexes whose match is a *mention* of that observation. Negation/uncertainty
# are decided afterwards from triggers around (and inside) the mention span.
_MENTIONS: dict[str, list[str]] = {
    "Enlarged Cardiomediastinum": [
        r"\b(?:enlarged|widened|wide|prominent)\s+(?:cardio)?mediastin\w*",
        r"\b(?:cardio)?mediastin\w*\s+(?:silhouette|contour|contours|shadow)s?\s+(?:is\s+|are\s+|appears?\s+)?(?:not\s+)?(?:mildly\s+|slightly\s+)?(?:enlarged|widened|prominent)",
        r"\bmediastinal\s+widening\b",
        r"\bmediastinum\s+(?:is\s+|appears\s+)?(?:not\s+)?(?:mildly\s+|slightly\s+)?(?:enlarged|widened|wide|prominent)",
    ],
    "Cardiomegaly": [
        r"\bcardiomegaly\b",
        r"\bcardiac\s+enlargement\b",
        r"\benlarge(?:d|ment\s+of\s+the)\s+(?:heart|cardiac\s+(?:silhouette|shadow|size))",
        r"\b(?:heart|cardiac\s+(?:silhouette|shadow|size))(?:\s+size)?\s+(?:is\s+|appears\s+|remains\s+)?(?:not\s+)?(?:mildly\s+|moderately\s+|markedly\s+|severely\s+|slightly\s+)?enlarged\b",
    ],
    "Lung Opacity": [
        r"\bopacit(?:y|ies)\b",
        r"\bopacification\b",
        r"\binfiltrat(?:e|es|ion|ive)\b",
        r"\bair\s*-?\s*space\s+(?:disease|process)\b",
        r"\binterstitial\s+(?:markings?|opacities|prominence|pattern|thickening)\b",
        r"\breticular\s+(?:markings?|opacities|pattern)\b",
        r"\bhaz(?:y|iness)\b",
    ],
    "Lung Lesion": [
        r"\bnodul(?:e|es|ar)\b",
        r"\bgranulom(?:a|as|ata|atous)\b",
        r"\b(?<!soft\s)(?<!tissue\s)mass(?:es)?\b",
        r"\b(?<!lytic\s)(?<!sclerotic\s)(?<!osseous\s)(?<!bony\s)(?<!skin\s)lesions?\b",
        r"\b(?:tumor|tumour|neoplasm|carcinoma|malignancy)\b",
        r"\bcavitary\b",
    ],
    "Edema": [
        r"\bedema\b",
        r"\boedema\b",
        r"\b(?:vascular|pulmonary|venous)\s+congestion\b",
        r"\bchf\b",
    ],
    "Consolidation": [r"\bconsolidat(?:ion|ions|ive|ed)\b"],
    "Pneumonia": [r"\b(?:broncho)?pneumonias?\b", r"\bpneumonitis\b", r"\b(?:pulmonary|lung)\s+infection\b", r"\binfectious\s+process\b"],
    "Atelectasis": [r"\batelecta(?:sis|tic|ses)\b", r"\b(?:lobar|lung|segmental)\s+collapse\b", r"\bcollapse\s+of\s+the\b"],
    "Pneumothorax": [r"\bpneumothora(?:x|ces)\b", r"\bhydropneumothorax\b"],
    "Pleural Effusion": [
        r"\b(?<!pericardial\s)effusions?\b",
        r"\bpleural\s+fluid\b",
        r"\bblunt(?:ing|ed)\s+(?:of\s+)?(?:the\s+)?(?:(?:left|right|bilateral|both)\s+)?(?:lateral\s+|posterior\s+)?costophrenic",
        r"\bcostophrenic\s+(?:angle|sulcus|sulci|angles)\s+(?:is\s+|are\s+)?(?:not\s+)?blunt(?:ed|ing)\b",
    ],
    "Pleural Other": [r"\bpleural\s+(?:thickening|plaques?|calcifications?|scarring)\b", r"\bfibrothorax\b", r"\bpleural\s+based\s+(?:density|opacity)\b"],
    "Fracture": [r"\bfractur(?:e|es|ed)\b", r"\bfx\b"],
    "Support Devices": [
        r"\bpacemaker\b", r"\bpacer\b", r"\bdefibrillator\b", r"\baicd\b", r"\bicd\b",
        r"\bcatheters?\b", r"\bpicc\b", r"\bcentral\s+(?:venous\s+)?line\b", r"\bport-?a-?cath\b", r"\bport\b",
        r"\bendotracheal\b", r"\bet\s+tube\b", r"\b(?:nasogastric|ng|enteric|feeding|chest|tracheostomy)\s+tubes?\b",
        r"\btracheostomy\b", r"\bstents?\b", r"\bsternotomy\s+wires?\b", r"\bleads?\b(?=.*\b(?:pacemaker|pacer|defibrillator|aicd)\b)",
    ],
}

# Patterns whose match should be labelled UNCERTAIN regardless of triggers (borderline statements).
_UNCERTAIN_MENTIONS: dict[str, list[str]] = {
    "Cardiomegaly": [
        r"\bheart\s+size\s+(?:is\s+)?(?:at\s+the\s+)?(?:upper\s+limits?\s+of\s+normal|top\s*-?\s*normal|borderline)",
        r"\bborderline\s+(?:cardiomegaly|heart\s+size|enlarged\s+heart|cardiac\s+enlargement)",
    ],
}

MENTION_PATTERNS: dict[str, list[re.Pattern[str]]] = {k: [re.compile(p) for p in v] for k, v in _MENTIONS.items()}
UNCERTAIN_MENTION_PATTERNS: dict[str, list[re.Pattern[str]]] = {k: [re.compile(p) for p in v] for k, v in _UNCERTAIN_MENTIONS.items()}

# --- Normal-statement rules (conservative, label-specific) --------------------------------------
# A matching sentence sets ONLY the listed labels to NEG. Sentences containing any of the
# ``_NORMAL_BLOCKERS`` words are skipped entirely (conservative).
_NORMAL_BLOCKERS = re.compile(r"\b(?:upper\s+limits?|borderline|top\s*-?\s*normal|enlarg\w*|widen\w*|prominent|except|but|however)\b")

NORMAL_PHRASES: list[tuple[re.Pattern[str], dict[str, str]]] = [
    # Heart named explicitly -> Cardiomegaly only.
    (re.compile(r"\bheart(?:\s+size)?\b[^;:]{0,40}?\b(?:normal|within\s+normal\s+limits|unremarkable)\b"), {"Cardiomegaly": "NEG"}),
    (re.compile(r"\bnormal\s+(?:heart(?:\s+size)?|cardiac\s+(?:size|silhouette))\b"), {"Cardiomegaly": "NEG"}),
    (re.compile(r"\bcardiac\s+(?:size|silhouette)\b[^;:]{0,40}?\b(?:normal|within\s+normal\s+limits|unremarkable)\b"), {"Cardiomegaly": "NEG"}),
    # Cardiomediastinal / mediastinal silhouette -> Enlarged Cardiomediastinum only.
    (re.compile(r"\b(?:cardio)?mediastin\w*(?:\s+(?:silhouette|contours?|shadow))?\b[^;:]{0,40}?\b(?:normal|within\s+normal\s+limits|unremarkable)\b"), {"Enlarged Cardiomediastinum": "NEG"}),
    (re.compile(r"\bnormal\s+(?:cardio)?mediastin\w*"), {"Enlarged Cardiomediastinum": "NEG"}),
    (re.compile(r"\bnormal\s+(?:heart\s+size|cardiac\s+(?:size|silhouette))\s+and\s+(?:cardio)?mediastin\w*"), {"Enlarged Cardiomediastinum": "NEG"}),
    # "Lungs are clear" -> Lung Opacity only.
    (re.compile(r"\blungs?\s+(?:are\s+|is\s+|appear\s+|remain\s+)?(?:well\s+expanded\s+and\s+)?clear\b"), {"Lung Opacity": "NEG"}),
    (re.compile(r"\bclear\s+lungs?\b"), {"Lung Opacity": "NEG"}),
]

# Generic normal statements: set NO label to NEG; they only contribute to the No Finding derivation.
GENERIC_NORMAL = [
    re.compile(r"\bno\s+(?:acute|active)\s+(?:cardiopulmonary|pulmonary|cardiac|chest|intrathoracic|radiographic)?\s*(?:abnormalit(?:y|ies)|disease|process|findings?|pathology)\b"),
    re.compile(r"\bnormal\s+(?:chest|exam(?:ination)?|study|radiograph|chest\s+x-?ray)\b"),
    re.compile(r"\b(?:negative|unremarkable)\s+(?:chest|exam(?:ination)?|study)\b"),
    re.compile(r"\bno\s+(?:acute\s+)?(?:cardiopulmonary|intrathoracic)\s+(?:abnormalit(?:y|ies)|disease|process)\b"),
]


def normal_blocked(sentence: str) -> bool:
    return bool(_NORMAL_BLOCKERS.search(sentence))
