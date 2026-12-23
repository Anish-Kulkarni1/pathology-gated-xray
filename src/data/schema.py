"""Shared constants: CheXpert label set and label-state encoding."""

from __future__ import annotations

import numpy as np

# The 14 CheXpert observation categories, in canonical order.
LABELS: list[str] = [
    "No Finding",
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
]
NUM_LABELS = len(LABELS)
LABEL_INDEX: dict[str, int] = {name: i for i, name in enumerate(LABELS)}
NO_FINDING = LABEL_INDEX["No Finding"]
SUPPORT_DEVICES = LABEL_INDEX["Support Devices"]

# "Findings": every label except No Finding (used for hallucination metrics and gate rule 1).
FINDING_LABELS: list[str] = [lab for lab in LABELS if lab != "No Finding"]
FINDING_MASK = np.array([lab != "No Finding" for lab in LABELS])
# "Pathologies": findings that contradict a normal study (Support Devices excluded), used in gate rule 2
# and in the No Finding derivation.
PATHOLOGY_MASK = np.array([lab not in ("No Finding", "Support Devices") for lab in LABELS])

# Label-state encoding. Stored in float arrays so that UNM can be NaN.
POS: float = 1.0
NEG: float = 0.0
UNC: float = -1.0
UNM: float = float("nan")

STATE_NAMES = {POS: "POS", NEG: "NEG", UNC: "UNC"}


def state_name(code: float) -> str:
    """Return 'POS' / 'NEG' / 'UNC' / 'UNM' for a state code."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "UNM"
    return STATE_NAMES[float(code)]


def parse_state(text: object) -> float:
    """Parse a human annotation ('POS', 'neg', 'UNC', 'UNM', '1', '0', '-1') into a state code."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        raise ValueError("empty annotation cell")
    t = str(text).strip().upper()
    mapping = {"POS": POS, "1": POS, "1.0": POS, "NEG": NEG, "0": NEG, "0.0": NEG,
               "UNC": UNC, "-1": UNC, "-1.0": UNC, "UNM": UNM, "": None}
    if t not in mapping or mapping[t] is None:
        raise ValueError(f"invalid annotation value: {text!r} (expected POS/NEG/UNC/UNM)")
    return mapping[t]


def positives(states: np.ndarray) -> np.ndarray:
    """Boolean mask of definite-positive states (NaN-safe)."""
    return np.nan_to_num(states, nan=-9.0) == POS


def negatives(states: np.ndarray) -> np.ndarray:
    return np.nan_to_num(states, nan=-9.0) == NEG


def uncertains(states: np.ndarray) -> np.ndarray:
    return np.nan_to_num(states, nan=-9.0) == UNC


def unmentioned(states: np.ndarray) -> np.ndarray:
    return np.isnan(states)
