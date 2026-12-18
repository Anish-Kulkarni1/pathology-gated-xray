"""Map Kaggle ``MeSH`` metadata to CheXpert labels (secondary comparison only, NOT ground truth).

Only unambiguous major terms are mapped. The metadata carries no negation/uncertainty distinction:
a label absent from the metadata is *absent*, not negative. Unmapped terms are reported.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd

from src.data.schema import LABEL_INDEX, NUM_LABELS

# major term (lower-case, before the first "/") -> CheXpert label
MAJOR_TERM_MAP: dict[str, str] = {
    "cardiomegaly": "Cardiomegaly",
    "pulmonary atelectasis": "Atelectasis",
    "atelectasis": "Atelectasis",
    "opacity": "Lung Opacity",
    "infiltrate": "Lung Opacity",
    "airspace disease": "Lung Opacity",
    "pleural effusion": "Pleural Effusion",
    "pneumothorax": "Pneumothorax",
    "pneumonia": "Pneumonia",
    "pulmonary edema": "Edema",
    "edema": "Edema",
    "pulmonary congestion": "Edema",
    "consolidation": "Consolidation",
    "nodule": "Lung Lesion",
    "mass": "Lung Lesion",
    "calcified granuloma": "Lung Lesion",
    "granuloma": "Lung Lesion",
    "granulomatous disease": "Lung Lesion",
    "lung neoplasms": "Lung Lesion",
    "fractures, bone": "Fracture",
    "catheters, indwelling": "Support Devices",
    "pacemaker, artificial": "Support Devices",
    "implanted medical device": "Support Devices",
    "medical device": "Support Devices",
    "tube, inserted": "Support Devices",
    "stents": "Support Devices",
}
# Terms that need a qualifier to be unambiguous: (major, qualifier substring) -> label
QUALIFIED_MAP: list[tuple[str, str, str]] = [
    ("mediastinum", "enlarged", "Enlarged Cardiomediastinum"),
    ("mediastinum", "widen", "Enlarged Cardiomediastinum"),
    ("pleura", "thickening", "Pleural Other"),
    ("ribs", "fracture", "Fracture"),
]


def parse_mesh(value: object) -> tuple[np.ndarray, bool, list[str]]:
    """Return (positive mask over labels, is_explicit_normal, unmapped major terms)."""
    pos = np.zeros(NUM_LABELS, dtype=bool)
    unmapped: list[str] = []
    text = "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)
    terms = [t.strip() for t in text.split(";") if t.strip()]
    is_normal = len(terms) == 1 and terms[0].lower() == "normal"
    for term in terms:
        parts = [p.strip().lower() for p in term.split("/")]
        major, quals = parts[0], parts[1:]
        if major == "normal":
            continue
        label = MAJOR_TERM_MAP.get(major)
        if label is None:
            for maj, qual, lab in QUALIFIED_MAP:
                if major == maj and any(qual in q for q in quals):
                    label = lab
                    break
        if label:
            pos[LABEL_INDEX[label]] = True
        elif label is None:
            unmapped.append(major)
    return pos, is_normal, unmapped


def mesh_matrix(values: pd.Series) -> tuple[np.ndarray, np.ndarray, Counter]:
    """Positive matrix (n, L), explicit-normal vector (n,), Counter of unmapped terms."""
    pos_rows, normals, unmapped = [], [], Counter()
    for v in values:
        p, n, u = parse_mesh(v)
        pos_rows.append(p)
        normals.append(n)
        unmapped.update(u)
    pos = np.stack(pos_rows) if pos_rows else np.zeros((0, NUM_LABELS), dtype=bool)
    normal = np.array(normals, dtype=bool)
    pos[:, LABEL_INDEX["No Finding"]] = normal
    return pos, normal, unmapped


def cohen_kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    n = len(a)
    if n == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)
