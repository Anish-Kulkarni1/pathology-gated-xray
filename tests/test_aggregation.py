"""Per-projection study aggregation: single-view, two-view and repeated-projection studies."""

import numpy as np
import pytest

from src.vision.aggregate_views import aggregate_study_embeddings, canonical_projection, l2_normalize


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


@pytest.fixture
def views():
    rng = np.random.default_rng(0)
    return rng.normal(size=(6, 16)) * rng.uniform(0.5, 5.0, size=(6, 1))  # deliberately non-unit norms


def test_single_frontal_view_is_its_normalised_embedding(views):
    out = aggregate_study_embeddings(views[:1], ["a"], ["a"], ["Frontal"])
    assert np.allclose(out[0], _unit(views[0]), atol=1e-6)


def test_single_lateral_view_is_its_normalised_embedding(views):
    out = aggregate_study_embeddings(views[:1], ["a"], ["a"], ["Lateral"])
    assert np.allclose(out[0], _unit(views[0]), atol=1e-6)


def test_two_view_study_is_normalised_mean_of_normalised_views(views):
    out = aggregate_study_embeddings(views[:2], ["a", "a"], ["a"], ["Frontal", "Lateral"])
    expected = _unit(_unit(views[0]) + _unit(views[1]))
    assert np.allclose(out[0], expected, atol=1e-6)


def test_view_norm_does_not_change_weight(views):
    scaled = views[:2].copy()
    scaled[0] *= 100.0
    a = aggregate_study_embeddings(views[:2], ["a", "a"], ["a"], ["Frontal", "Lateral"])
    b = aggregate_study_embeddings(scaled, ["a", "a"], ["a"], ["Frontal", "Lateral"])
    assert np.allclose(a, b, atol=1e-6)


def test_repeated_frontal_gives_projections_equal_weight(views):
    f1, f2, lat = views[0], views[1], views[2]
    out = aggregate_study_embeddings(views[:3], ["a"] * 3, ["a"], ["Frontal", "Frontal", "Lateral"])
    frontal = _unit(_unit(f1) + _unit(f2))
    expected = _unit(frontal + _unit(lat))
    assert np.allclose(out[0], expected, atol=1e-6)
    naive = _unit(_unit(f1) + _unit(f2) + _unit(lat))  # the old per-view mean, which double-counts frontal
    assert not np.allclose(out[0], naive, atol=1e-4)


def test_repeated_lateral_and_two_frontals_two_laterals(views):
    out = aggregate_study_embeddings(views[:4], ["a"] * 4, ["a"], ["Frontal", "Frontal", "Lateral", "Lateral"])
    expected = _unit(_unit(_unit(views[0]) + _unit(views[1])) + _unit(_unit(views[2]) + _unit(views[3])))
    assert np.allclose(out[0], expected, atol=1e-6)


def test_repeated_single_projection_only(views):
    out = aggregate_study_embeddings(views[:2], ["a", "a"], ["a"], ["Lateral", "Lateral"])
    assert np.allclose(out[0], _unit(_unit(views[0]) + _unit(views[1])), atol=1e-6)


def test_view_order_and_study_order_invariance(views):
    uids = ["b", "a", "b", "a", "b"]
    proj = ["Frontal", "Frontal", "Lateral", "Lateral", "Frontal"]
    out = aggregate_study_embeddings(views[:5], uids, ["a", "b"], proj)
    perm = [4, 3, 2, 1, 0]
    out2 = aggregate_study_embeddings(views[perm], [uids[i] for i in perm], ["b", "a"], [proj[i] for i in perm])
    assert np.allclose(out[0], out2[1], atol=1e-6) and np.allclose(out[1], out2[0], atol=1e-6)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_views_of_different_studies_never_mix(views):
    out = aggregate_study_embeddings(views[:3], ["a", "b", "b"], ["a", "b"], ["Frontal", "Frontal", "Lateral"])
    assert np.allclose(out[0], _unit(views[0]), atol=1e-6)


def test_frontal_only_ablation(views):
    proj = ["Frontal", "Frontal", "Lateral"]
    fo = aggregate_study_embeddings(views[:3], ["a"] * 3, ["a"], proj, frontal_only=True)
    assert np.allclose(fo[0], _unit(_unit(views[0]) + _unit(views[1])), atol=1e-6)
    lat_only = aggregate_study_embeddings(views[2:3], ["a"], ["a"], ["Lateral"], frontal_only=True)
    assert np.allclose(lat_only[0], _unit(views[2]), atol=1e-6)  # lateral-only study keeps its lateral


def test_errors_unknown_projection_missing_study_and_degenerate(views):
    with pytest.raises(ValueError):
        aggregate_study_embeddings(views[:1], ["a"], ["a"], ["Oblique"])
    with pytest.raises(KeyError):
        aggregate_study_embeddings(views[:1], ["a"], ["a", "zzz"], ["Frontal"])
    v = np.stack([views[0], -views[0]])
    with pytest.raises(ValueError):
        aggregate_study_embeddings(v, ["a", "a"], ["a"], ["Frontal", "Lateral"])
    with pytest.raises(ValueError):
        aggregate_study_embeddings(views[:2], ["a"], ["a"], ["Frontal", "Lateral"])


def test_canonical_projection_and_l2():
    assert canonical_projection(" Frontal ") == "frontal" and canonical_projection("LATERAL") == "lateral"
    assert np.allclose(np.linalg.norm(l2_normalize(np.ones((2, 3))), axis=1), 1.0)
