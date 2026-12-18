import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.schema import LABEL_INDEX, NUM_LABELS  # noqa: E402


def make_states(**labels: str) -> np.ndarray:
    """Build a label-state row from keyword args like Cardiomegaly='POS' (spaces as underscores)."""
    code = {"POS": 1.0, "NEG": 0.0, "UNC": -1.0, "UNM": np.nan}
    row = np.full(NUM_LABELS, np.nan)
    for k, v in labels.items():
        row[LABEL_INDEX[k.replace("_", " ")]] = code[v]
    return row


@pytest.fixture
def states():
    return make_states
