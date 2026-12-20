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


PAGES = ["analysis", "results", "report", "performance", "about"]


@needs_full
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_private_cache(page, tmp_path, monkeypatch):
    """With no private cache every page still renders, with an explanatory state instead of a crash."""
    at = _run_page(page, {"RADAI_PRIVATE_DIR": str(tmp_path)}, monkeypatch)
    assert not at.exception, at.exception


def test_navigation_lists_exactly_the_product_pages():
    src = (APP / "rad_ai.py").read_text()
    assert re.findall(r'V / "(\w+)\.py"', src) == PAGES
    assert all((APP / "views" / f"{p}.py").is_file() for p in PAGES)


@needs_full
def test_analysis_page_offers_upload_and_refuses_unverified_inference(tmp_path, monkeypatch):
    at = _run_page("analysis", {"RADAI_PRIVATE_DIR": str(tmp_path)}, monkeypatch)
    assert not at.exception
    assert "Chest X-ray Analysis" in " ".join(m.value for m in at.markdown)
    assert any("Live analysis is unavailable" in m.value for m in at.markdown)


@needs_full
@pytest.mark.parametrize("page", ["results", "report"])
def test_pages_without_a_study_point_to_analysis(page, tmp_path, monkeypatch):
    at = _run_page(page, {"RADAI_PRIVATE_DIR": str(tmp_path)}, monkeypatch)
    assert any("No study analysed yet" in m.value for m in at.markdown)
    assert "Go to Analysis" in {b.label for b in at.button}


# --- upload validation and the analysis service --------------------------------------------------------
def _img(fmt: str = "PNG", size=(256, 240), color=100) -> bytes:
    import io

    from PIL import Image

    b = io.BytesIO()
    Image.new("L", size, color).save(b, fmt)
    return b.getvalue()


def test_validate_image_accepts_png_and_jpeg_and_assigns_projections():
    from radai import service

    views: list[dict] = []
    views.append(service.validate_image("a.png", _img("PNG"), views))
    views.append(service.validate_image("b.jpg", _img("JPEG", color=30), views))
    assert [v["projection"] for v in views] == ["Frontal", "Lateral"]
    assert views[0]["format"] == "PNG" and views[1]["format"] == "JPEG" and views[0]["w"] == 256


@pytest.mark.parametrize("name,data,why", [
    ("empty.png", b"", "empty"),
    ("notes.png", b"this is not an image", "not a readable image"),
    ("tiny.png", _img(size=(64, 64)), "too small"),
    ("anim.gif", _img("GIF"), "not supported"),
])
def test_validate_image_rejects_bad_files_with_a_reason(name, data, why):
    from radai import service

    with pytest.raises(service.ImageRejected, match=why):
        service.validate_image(name, data, [])


def test_validate_image_rejects_duplicates_and_too_many_views():
    from radai import service

    v = [service.validate_image("a.png", _img(), [])]
    with pytest.raises(service.ImageRejected, match="already in the study"):
        service.validate_image("copy.png", _img(), v)
    full = [{"sha": str(i), "projection": "Frontal"} for i in range(service.MAX_VIEWS)]
    with pytest.raises(service.ImageRejected, match="at most"):
        service.validate_image("e.png", _img(color=7), full)


def test_analyse_calls_the_encoder_then_the_classifier_without_altering_outputs():
    from radai import service
    from radai.inference import EncodedStudy

    calls = []
    emb = np.linspace(-1, 1, 32).astype(np.float32)
    emb /= np.linalg.norm(emb)

    def fake_encode(paths_, views):
        calls.append(views)
        return EncodedStudy(emb, np.stack([emb, emb]), {"dim": 32, "frozen_ok": True, "n_views": 2, "study_norm": 1.0})

    clf = FakeClassifier(32)
    views = [service.validate_image("f.png", _img(), [])]
    views.append(service.validate_image("l.png", _img(color=9), views))
    case = service.analyse(paths(), clf, views, encode=fake_encode)
    assert [(n, p) for _, n, p in calls[0]] == [("f.png", "Frontal"), ("l.png", "Lateral")]   # bytes, name, projection
    np.testing.assert_array_equal(case.probs, clf.predict_proba(emb[None, :])[0])
    assert case.kind == "live" and np.array_equal(case.emb, emb) and case.meta["encode_s"] >= 0
    with pytest.raises(service.ImageRejected):
        service.analyse(paths(), clf, [], encode=fake_encode)


def test_signals_follow_the_frozen_gate_thresholds():
    from radai import service

    s = {x.label: x for x in service.signals({"A": 0.95, "B": 0.5, "C": 0.1, "D": float("nan")}, {"A", "B"}, 0.4, 0.9)}
    assert (s["A"].level, s["B"].level, s["C"].level, s["D"].level) == ("likely", "uncertain", "unlikely", "not_assessed")
    assert s["A"].gate and not s["C"].gate and s["D"].p is None
    order = [x.label for x in service.signals({"A": 0.2, "B": 0.7, "D": float("nan")}, set(), 0.4, 0.9)]
    assert order == ["B", "A", "D"]


@needs_full
def test_decisions_cover_accepted_reselected_and_abstained_and_match_the_gate(private):
    """Every verdict and explanation is derived from the pipeline's own gate decision."""
    from radai import service
    from radai.retrieval_demo import DemoEngine, Settings

    root, clf = private
    eng = DemoEngine(paths(root), clf)
    active = set(eng.frozen["active_labels"])
    seen = set()
    rng = np.random.default_rng(3)
    for t in range(120):
        s = Settings(k=int(rng.integers(1, 6)), tau_pos=float(rng.uniform(0, .8)), tau_abn=float(rng.uniform(.3, 1)),
                     alpha=0.0, theta=None, frozen=False)
        uid = eng.val_uids[t % len(eng.val_uids)]
        res = eng.run(eng.val_emb[eng.val_uids.index(uid)], s, val_uid=uid)
        d = service.decide(res, active)
        seen.add(d.verdict)
        j = res.chosen["C2"]
        assert d.verdict == ("abstained" if j < 0 else "accepted" if j == res.chosen["C1"] else "reselected")
        if d.gated is not None:
            assert not d.gated.candidate.rejected and not d.gated.contradict and d.gated.status == "selected"
        else:
            assert all(c.rejected for c in res.candidates) and len(d.rejected) == len(res.candidates)
        for a in d.rejected:
            assert a.candidate.rejected and a.reasons
        for j2 in range(len(res.candidates)):
            a = service.assess(res, j2, active)
            assert bool(a.reasons) == a.candidate.rejected
            assert {x for x, _ in a.contradict} == {x for x, _ in a.candidate.rule1}
    assert seen == {"accepted", "reselected", "abstained"}


@needs_full
@pytest.mark.parametrize("page", ["results", "report"])
def test_result_pages_render_an_open_case(page, private, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from radai import cases
    from radai.retrieval_demo import DemoEngine

    root, clf = private
    monkeypatch.setenv("RADAI_PRIVATE_DIR", str(root))
    import radai.ui as ui_mod

    monkeypatch.setattr(ui_mod, "engine_or_none", lambda p: (DemoEngine(p, clf), None))
    eng = DemoEngine(paths(root), clf)
    for i in range(len(eng.val_uids)):
        case = cases.Case(kind="demo", title=f"Validation study v{i}", emb=eng.val_emb[i], probs=eng.val_probs[i], views=[],
                          val_uid=eng.val_uids[i])
        at = AppTest.from_file(str(APP / "views" / f"{page}.py"), default_timeout=120)
        at.session_state["rx_case"] = case
        at.run()
        assert not at.exception, at.exception
        text = " ".join(m.value for m in at.markdown)
        r = cases.run(eng, case)
        if page == "results":
            assert "Pathology Analysis" in text and "Naive retrieval" in text
        elif r.chosen["C2"] < 0:
            assert "No report selected" in text
        else:
            assert f"historical report #{r.candidates[r.chosen['C2']].uid}" in text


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


def test_research_outputs_are_unchanged_by_the_app():
    """The app is presentation only: frozen config, results and research code match the last commit."""
    import subprocess

    r = subprocess.run(["git", "status", "--porcelain", "--", "results", "configs", "src", "experiments"],
                       cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git checkout")
    assert r.stdout.strip() == "", r.stdout


# --- theme ----------------------------------------------------------------------------------------------
def test_theme_remap_is_identity_in_light_and_maps_surfaces_in_dark(monkeypatch):
    import streamlit as st
    from radai import theme

    css = ".a{background:#fff;color:#0b1f3a;border:1px solid #e6eaf0}.b{color:#fff;background:#0d7f7a}.c{color:#123456}"
    monkeypatch.setattr(st, "session_state", {theme.KEY: "light"})
    assert theme.remap(css) == css
    monkeypatch.setattr(st, "session_state", {theme.KEY: "dark"})
    out = theme.remap(css)
    assert f"background:{theme.PANEL}" in out and f"color:{theme.TEXT}" in out and theme.BORDER in out
    assert "color:#FFFFFE" in out            # white text on the teal accent stays white
    assert "#123456" in out                  # colours outside the light palette are left alone
    assert "#fff;" not in out.lower() and "#e6eaf0" not in out.lower()


_LIGHT_SURFACES = re.compile(r"background(?:-color)?:\s*(#fff\b|#ffffff\b|#f5f7fa|#fbfcfd|#f3f6f9)", re.I)


@needs_full
@pytest.mark.parametrize("mode", ["light", "dark"])
@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_in_both_themes(page, mode):
    """Each page renders in both themes; in dark mode no light-theme surface colour reaches the page."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP / "views" / f"{page}.py"), default_timeout=120)
    at.session_state["rd_theme"] = mode
    at.run()
    assert not at.exception, at.exception
    html = " ".join(m.value for m in at.markdown)
    if mode == "dark":
        assert not _LIGHT_SURFACES.search(html), _LIGHT_SURFACES.search(html).group(0)


def test_table_helper_escapes_and_formats(monkeypatch):
    from radai import ui

    seen = []
    monkeypatch.setattr(ui, "html_", seen.append)
    ui.table(pd.DataFrame({"Rank": [1], "Report": ["<b>x</b>"], "Similarity": [0.98765], "Decision": ["rejected"]}),
             digits=3, pills={"Decision": {"rejected": "bad"}})
    out = seen[0]
    assert "&lt;b&gt;x&lt;/b&gt;" in out and "0.988" in out and 'rx-badge bad">rejected' in out
