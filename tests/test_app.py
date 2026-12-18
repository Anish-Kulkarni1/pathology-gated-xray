"""Tests for the RAD-AI dashboard (app/).

* Data layer: loaders return exactly what the saved files contain, and missing files raise with the path.
* Traceability: the dashboard's numbers equal those in the auto-generated RESULTS.md.
* Retrieval demo: every explanation agrees with the pipeline's own gating decision (synthetic library).
* Inference guard: a classifier whose hash does not match the frozen config is refused.
* Pages: each Streamlit page runs headless without raising (AppTest).

Real results (results/full) are aggregate files committed to the repo; private artifacts are replaced
with synthetic ones, so these tests need no dataset access.
"""

from __future__ import annotations

import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
for p in (str(REPO), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from radai import artifacts as art  # noqa: E402
from radai import charts  # noqa: E402
from radai.paths import Paths  # noqa: E402
from src.data.schema import LABELS, NEG, POS, UNC  # noqa: E402

FULL = REPO / "results" / "full"
needs_full = pytest.mark.skipif(not (FULL / "test" / "metrics.json").is_file(), reason="results/full not present")


def paths(private: Path | None = None) -> Paths:
    return Paths(repo=REPO, run="full", private=private or REPO / "cache" / "__absent__")


# --- data layer --------------------------------------------------------------------------------------
def test_missing_artifact_reports_path(tmp_path):
    p = Paths(repo=tmp_path, run="nope", private=tmp_path)
    with pytest.raises(art.ArtifactMissing) as e:
        art.metrics(p)
    assert e.value.path == tmp_path / "results" / "nope" / "test" / "metrics.json"


def test_private_status_lists_every_missing_file(tmp_path):
    st = art.private_status(paths(tmp_path))
    assert not st.present and set(st.missing) == set(art.PRIVATE_FILES)


@needs_full
def test_conditions_long_is_a_lossless_view_of_metrics_json():
    m = art.metrics(paths())
    long = art.conditions_long(m)
    for cond, mets in m["conditions"].items():
        v = mets["halluc_U_study_rate_ans"]
        row = long[(long.condition == cond) & (long.metric == "halluc_U_study_rate_ans")].iloc[0]
        assert (row.value, row.lo, row.hi) == (v["value"], v["ci_low"], v["ci_high"])
    paired = art.paired_long(m)
    d = paired[(paired.comparison == "C2-C1") & (paired.metric == "halluc_U_study_rate_ans")].iloc[0]
    assert d["diff"] == m["paired_differences"]["C2-C1"]["halluc_U_study_rate_ans"]["diff"]


@needs_full
def test_dashboard_numbers_match_results_md():
    """Every condition's coverage / U / micro-F1 in RESULTS.md equals what the dashboard reads."""
    m = art.metrics(paths())
    text = (FULL / "RESULTS.md").read_text()
    for cond in ("C1", "C2", "A", "B", "B1", "B2", "B3"):
        row = re.search(rf"^\| {re.escape(cond)} \| (.+)$", text, re.M).group(1).split(" | ")
        cov, u = (float(x.split()[0]) for x in row[:2])
        mf1 = float(row[4].split()[0])
        c = m["conditions"][cond]
        assert round(c["coverage"]["value"], 3) == cov
        assert round(c["halluc_U_study_rate_ans"]["value"], 3) == u
        assert round(c["micro_f1_14_ans"]["value"], 3) == mf1


@needs_full
def test_frozen_config_hash_matches_sidecar_and_run_record():
    sha, ok = art.frozen_sha_matches(paths())
    assert ok
    assert art.run_record(paths())["runs"][-1]["frozen_sha256"] == sha


@needs_full
def test_all_charts_build_from_saved_results():
    p = paths()
    m = art.metrics(p)
    long, paired = art.conditions_long(m), art.paired_long(m)
    inj = art.injection(p)
    charts.condition_bars(long, "halluc_U_study_rate_ans", ["C1", "C2", "B3"])
    charts.forest(paired, "C2-C1", ["halluc_U_study_rate_ans", "coverage"])
    charts.per_label_f1(art.per_label(p, ["C1", "C2"]), ["C1", "C2"], {"Edema"})
    charts.auroc_bars(art.classifier_per_label(p), 0.65)
    charts.injection_lines(inj, "halluc_U_study_rate_ans", ["C1", "C2"])
    charts.tradeoff_scatter(inj, ["C1", "C2"])
    fz = art.frozen_config(p)
    charts.val_grid_scatter(art.val_grid(p), {k: v["val"] for k, v in fz["conditions"].items() if "val" in v})
    charts.oracle_headroom(art.posthoc_sweep(p), 0.29)
    charts.naive_vs_gated(long, ["halluc_U_study_rate_ans", "micro_f1_14_ans", "coverage"])
    charts.mini_injection(inj, "halluc_U_study_rate_ans")
    probs = {lab: i / len(LABELS) for i, lab in enumerate(LABELS)}
    charts.probability_bars(probs, set(fz["active_labels"]), {"Edema": 0.8}, 0.4, 0.9)


# --- synthetic private cache -----------------------------------------------------------------------
class FakeClassifier:
    """Deterministic stand-in with the classifier's predict_proba contract (NaN = no classifier)."""

    def __init__(self, d: int, seed: int = 0) -> None:
        self.w = np.random.default_rng(seed).normal(size=(d, len(LABELS)))

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-3 * (np.asarray(X) @ self.w)))
        p[:, [LABELS.index(x) for x in ("Atelectasis", "Pleural Other", "Support Devices")]] = np.nan
        return p


def _unit(rng, n, d):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _states(rng, n):
    s = rng.choice([POS, NEG, UNC, np.nan], size=(n, len(LABELS)), p=[0.2, 0.35, 0.05, 0.4])
    nf = LABELS.index("No Finding")
    s[:, nf] = np.where(rng.random(n) < 0.4, POS, NEG)
    return s


@pytest.fixture()
def private(tmp_path):
    rng = np.random.default_rng(7)
    d, ntr, nva = 32, 60, 12
    tr_u = [f"t{i}" for i in range(ntr)]
    va_u = [f"v{i}" for i in range(nva)]
    for sub in ("emb", "splits", "labels", "probs", "models"):
        (tmp_path / sub).mkdir()
    np.save(tmp_path / "emb" / "train_image.npy", _unit(rng, ntr, d))
    np.save(tmp_path / "emb" / "train_text.npy", _unit(rng, ntr, d))
    np.save(tmp_path / "emb" / "val_image.npy", _unit(rng, nva, d))
    (tmp_path / "splits" / "train_uids.txt").write_text("\n".join(tr_u))
    (tmp_path / "splits" / "val_uids.txt").write_text("\n".join(va_u))
    for name, uids in (("train", tr_u), ("val", va_u)):
        df = pd.DataFrame(_states(rng, len(uids)), columns=LABELS)
        df.insert(0, "uid", uids)
        df.to_parquet(tmp_path / "labels" / f"{name}_labels.parquet")
    return tmp_path, FakeClassifier(d)


@needs_full
def test_demo_explanations_agree_with_pipeline_decisions(private):
    from radai.retrieval_demo import DemoEngine, Settings

    root, clf = private
    eng = DemoEngine(paths(root), clf)
    assert eng.audit["library_equals_train_split"] and eng.audit["val_or_test_uids_in_library"] == 0
    rng = np.random.default_rng(1)
    n_abstain = 0
    for trial in range(60):
        s = Settings(k=int(rng.integers(1, 8)), tau_pos=float(rng.uniform(0, 0.8)), tau_abn=float(rng.uniform(0.3, 1.0)),
                     alpha=float(rng.choice([0, 0.25, 0.5, 1.0])), theta=None, frozen=False)
        uid = eng.val_uids[trial % len(eng.val_uids)]
        res = eng.run(eng.val_emb[eng.val_uids.index(uid)], s, val_uid=uid)
        for c in res.candidates:
            # an explanation exists exactly when the pipeline rejected the candidate
            assert c.rejected == (bool(c.rule1) or c.rule2 is not None)
            for lab, p in c.rule1:
                assert c.states[lab] == "POS" and p < s.tau_pos and lab in eng.frozen["active_labels"]
            if c.rule2:
                assert c.states["No Finding"] == "POS" and c.rule2[1] > s.tau_abn
            assert abs(sum(c.score_terms.values()) - c.score_a) < 1e-6
        j = res.chosen["C2"]
        first_ok = next((i for i, c in enumerate(res.candidates) if not c.rejected), -1)
        assert j == first_ok                                   # first accepted, else abstain
        if j >= 0:
            assert not res.candidates[j].rejected               # a rejected report is never returned
        else:
            n_abstain += 1
            assert res.outcome["C2"]["abstained"]
        assert res.chosen["A"] == int(np.argmin([c.score_a for c in res.candidates]))
        assert res.chosen["C1"] == 0
    assert n_abstain > 0  # the abstention path was exercised


def test_classifier_with_wrong_hash_is_refused(tmp_path):
    from radai.inference import verify_classifier

    (tmp_path / "models").mkdir()
    with open(tmp_path / "models" / "classifier.pkl", "wb") as f:
        pickle.dump({"not": "the frozen classifier"}, f)
    model, chk = verify_classifier(paths(tmp_path))
    assert model is None and not chk.ok
    assert any("does not match" in n for n in chk.notes)


def test_neighbour_check_flags_far_queries():
    from radai.inference import neighbour_check

    rng = np.random.default_rng(0)
    base = _unit(rng, 1, 64)[0]
    train = _unit(rng, 50, 64) * 0.2 + base
    train /= np.linalg.norm(train, axis=1, keepdims=True)
    val = train[:10] + 0.01
    val /= np.linalg.norm(val, axis=1, keepdims=True)
    assert neighbour_check(val[0], train, val).in_range
    assert not neighbour_check(-base, train, val).in_range


# --- pages (headless) ------------------------------------------------------------------------------
def _run_page(name: str, env: dict | None = None, monkeypatch=None):
    from streamlit.testing.v1 import AppTest

    if env and monkeypatch:
        for k, v in env.items():
            monkeypatch.setenv(k, v)
    at = AppTest.from_file(str(APP / "views" / f"{name}.py"), default_timeout=120)
    at.run()
    return at


@needs_full
@pytest.mark.parametrize("page", ["home", "analysis", "recent", "results", "performance", "about"])
def test_every_page_renders_without_private_cache(page, tmp_path, monkeypatch):
    """With no private cache every page must still render, with an explanatory state instead of a crash."""
    at = _run_page(page, {"RADAI_PRIVATE_DIR": str(tmp_path)}, monkeypatch)
    assert not at.exception, at.exception


@needs_full
def test_analysis_page_refuses_without_verified_artifacts(tmp_path, monkeypatch):
    at = _run_page("analysis", {"RADAI_PRIVATE_DIR": str(tmp_path)}, monkeypatch)
    assert not at.exception
    assert any("Live inference is disabled" in m.value for m in at.markdown)
    assert all(not b.label.startswith("Analyse") or b.disabled for b in at.button)


@needs_full
def test_results_page_without_case_offers_next_steps(tmp_path, monkeypatch):
    at = _run_page("results", {"RADAI_PRIVATE_DIR": str(tmp_path)}, monkeypatch)
    assert any("No case open" in m.value for m in at.markdown)
    assert {"New analysis", "Load demo case"} <= {b.label for b in at.button}


@needs_full
def test_demo_catalog_uses_only_real_validation_studies_and_matches_decisions(private):
    from radai import cases
    from radai.retrieval_demo import DemoEngine

    root, clf = private
    eng = DemoEngine(paths(root), clf)
    probs = cases.saved_val_probs(paths(root), eng)
    cat = cases.build_catalog(eng, probs)
    assert {it["uid"] for it in cat} <= set(eng.val_uids)
    assert len({it["uid"] for it in cat}) == len(cat)
    for it in cat:
        case = cases.demo_case(eng, probs, it, [])
        r = cases.run(eng, case)
        if it["type"] == "abstained":
            assert r.chosen["C2"] < 0 and r.candidates[0].rejected
        elif it["type"] == "accepted":
            assert r.chosen["C2"] == 0 and not r.outcome["C1"]["unsupported"]
        else:
            assert case.depth == 5 and r.chosen["C2"] > 0 and r.candidates[0].rejected


@needs_full
def test_results_page_explains_an_open_demo_case(private, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from radai import cases
    from radai.retrieval_demo import DemoEngine

    root, clf = private
    monkeypatch.setenv("RADAI_PRIVATE_DIR", str(root))
    import radai.ui as ui_mod

    monkeypatch.setattr(ui_mod, "engine_or_none", lambda p: (DemoEngine(p, clf), None))
    eng = DemoEngine(paths(root), clf)
    case = cases.Case(kind="demo", title="Validation study v0", emb=eng.val_emb[0], probs=eng.val_probs[0], views=[], val_uid="v0")
    at = AppTest.from_file(str(APP / "views" / "results.py"), default_timeout=120)
    at.session_state["rx_case"] = case
    at.run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Candidate ranking" in text and ("Abstained" in text or "selected" in text or "accepted" in text)
