"""RAD-AI: a read-only research dashboard over the pathology-gated retrieval experiment.

The package never trains, tunes or re-runs the test evaluation. It reads saved artifacts
(``artifacts``), runs the saved frozen models for demonstrations (``inference``, ``retrieval_demo``)
and renders them (``charts``, ``ui``). Streamlit is imported only by ``ui`` and the page modules,
so the data layer can be unit-tested without a browser.
"""

CONDITIONS = ["B1", "B2", "C1", "C2", "A", "B", "oracle@K", "B3"]
MAIN_CONDITIONS = ["C1", "C2", "A", "B"]
CONDITION_NAMES = {
    "B1": "B1 · constant normal report",
    "B2": "B2 · random train report",
    "B3": "B3 · oracle (test labels, upper bound)",
    "oracle@K": "oracle@K (K = 1 in the frozen run)",
    "C1": "C1 · naive top-1 retrieval",
    "C2": "C2 · pathology hard gate",
    "A": "A · contradiction score",
    "B": "B · similarity + pathology rerank",
}
