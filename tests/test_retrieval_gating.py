import numpy as np
import pytest

from src.data.schema import LABEL_INDEX, NUM_LABELS
from src.retrieval.baselines import constant_normal_index, example_f1, oracle_at_k, oracle_indices
from src.retrieval.gating import ABSTAIN, contradiction_score, contradiction_select, hard_gate, naive_top1, rerank_select, zscore
from src.retrieval.index import CosineIndex
from src.retrieval.injection import corrupted_mask, inject
from src.retrieval.retriever import Library, Retriever
from tests.conftest import make_states

CM, EFF, NF = LABEL_INDEX["Cardiomegaly"], LABEL_INDEX["Pleural Effusion"], LABEL_INDEX["No Finding"]


def _norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --- FAISS / retriever ----------------------------------------------------------------------------
def test_faiss_ip_equals_numpy_cosine():
    rng = np.random.default_rng(0)
    lib, q = _norm(rng.normal(size=(50, 16))), _norm(rng.normal(size=(5, 16)))
    idx = CosineIndex(lib)
    sims, ind = idx.search(q, 10)
    ref = q @ lib.T
    assert np.allclose(sims, np.take_along_axis(ref, ind, 1), atol=1e-5)
    assert np.array_equal(ind[:, 0], ref.argmax(1))
    assert np.all(np.diff(sims, axis=1) <= 1e-6)
    assert np.allclose(idx.full_similarity(q), ref, atol=1e-5)


def test_index_rejects_unnormalised_vectors():
    with pytest.raises(ValueError):
        CosineIndex(np.ones((3, 4)))


def test_retriever_library_must_be_train_only():
    rng = np.random.default_rng(0)
    e = _norm(rng.normal(size=(3, 8)))
    lib = Library(["1", "2", "3"], ["a", "b", "c"], np.full((3, NUM_LABELS), np.nan), e, e)
    from src.data.integrity import DataIntegrityError

    with pytest.raises(DataIntegrityError):
        Retriever(lib, "image_to_image", train_uids=["1", "2"])
    r = Retriever(lib, "fused", train_uids=["1", "2", "3"])
    cands = r.query(e[0], 2)
    assert cands[0].library_idx == 0 and cands[0].rank == 0 and len(cands) == 2


def test_faiss_index_holds_exactly_the_train_library():
    rng = np.random.default_rng(1)
    e = _norm(rng.normal(size=(4, 8)))
    lib = Library(["t1", "t2", "t3", "t4"], list("abcd"), np.full((4, NUM_LABELS), np.nan), e, e)
    from src.data.integrity import DataIntegrityError

    for design in Retriever.DESIGNS:
        r = Retriever(lib, design, train_uids=["t1", "t2", "t3", "t4"], held_out_uids=["v1", "x1"])
        a = r.audit()
        assert a["library_equals_train_split"] and a["val_or_test_uids_in_library"] == 0 and a["library_size"] == 4
        assert all(n in (None, 4) for n in (a["faiss_ntotal_text"], a["faiss_ntotal_image"]))
        idx, _ = r.topk(e, 4)
        assert set(np.asarray(lib.uids)[idx].ravel()) <= {"t1", "t2", "t3", "t4"}
    leaky = Library(["t1", "v1"], ["a", "b"], np.full((2, NUM_LABELS), np.nan), e[:2], e[:2])
    with pytest.raises(DataIntegrityError):  # a val uid wrongly listed as train is still caught via held_out
        Retriever(leaky, "image_to_image", train_uids=["t1", "v1"], held_out_uids=["v1"])
    dup = Library(["t1", "t1"], ["a", "b"], np.full((2, NUM_LABELS), np.nan), e[:2], e[:2])
    with pytest.raises(DataIntegrityError):
        Retriever(dup, "image_to_image", train_uids=["t1"])
    with pytest.raises(TypeError):  # train_uids is mandatory
        Retriever(lib, "image_to_image")


# --- hard gate --------------------------------------------------------------------------------------
def _cands(*rows):
    return np.stack([np.stack(rows)])  # (1, K, L)


ACTIVE = np.ones(NUM_LABELS, bool)
ACTIVE[NF] = False


def test_rule1_rejects_unsupported_positive_and_walks_to_next():
    cs = _cands(make_states(Cardiomegaly="POS", No_Finding="NEG"), make_states(No_Finding="POS", Cardiomegaly="NEG"))
    probs = np.full((1, NUM_LABELS), 0.2)
    probs[0, CM] = 0.05
    sel = hard_gate(cs, probs, ACTIVE, tau_pos=0.1, tau_abn=0.9)
    assert sel.extra["rule1_rejections"][0, 0] and sel.choice[0] == 1


def test_rule2_rejects_normal_claim_when_classifier_confident():
    cs = _cands(make_states(No_Finding="POS"))
    probs = np.full((1, NUM_LABELS), 0.1)
    probs[0, EFF] = 0.95
    sel = hard_gate(cs, probs, ACTIVE, tau_pos=0.05, tau_abn=0.9)
    assert sel.extra["rule2_rejections"][0, 0] and sel.choice[0] == ABSTAIN


def test_abstains_and_never_returns_rejected_candidate():
    rng = np.random.default_rng(1)
    n, K = 200, 5
    cs = rng.choice([1.0, 0.0, -1.0, np.nan], size=(n, K, NUM_LABELS))
    probs = rng.random((n, NUM_LABELS))
    for tp, ta in [(0.1, 0.9), (0.5, 0.5), (0.9, 0.1)]:
        sel = hard_gate(cs, probs, ACTIVE, tp, ta)
        rej = sel.extra["rejected"]
        ans = sel.choice >= 0
        assert not rej[np.arange(n)[ans], sel.choice[ans]].any()
        assert np.array_equal(~ans, rej.all(axis=1))
        assert set(sel.reason[~ans]) <= {"abstain_all_rejected"}


def test_unc_claims_ignored_by_hard_gate_and_inactive_labels_ignored():
    cs = _cands(make_states(Cardiomegaly="UNC"))
    probs = np.zeros((1, NUM_LABELS))
    assert hard_gate(cs, probs, ACTIVE, 0.5, 0.99).choice[0] == 0
    cs = _cands(make_states(Cardiomegaly="POS"))
    inactive = ACTIVE.copy()
    inactive[CM] = False
    assert hard_gate(cs, probs, inactive, 0.5, 0.99).choice[0] == 0


# --- contradiction score (A) -------------------------------------------------------------------------
def test_contradiction_unc_is_exactly_half_of_pos():
    probs = np.full((1, NUM_LABELS), 0.3)
    w = np.ones(NUM_LABELS)
    s_pos = contradiction_score(_cands(make_states(Cardiomegaly="POS")), probs, ACTIVE, w, unc_weight=0.5)
    s_unc = contradiction_score(_cands(make_states(Cardiomegaly="UNC")), probs, ACTIVE, w, unc_weight=0.5)
    s_neg = contradiction_score(_cands(make_states(Cardiomegaly="NEG")), probs, ACTIVE, w, unc_weight=0.5)
    s_unm = contradiction_score(_cands(make_states()), probs, ACTIVE, w, unc_weight=0.5)
    assert np.isclose(s_pos[0, 0], 0.7) and np.isclose(s_unc[0, 0], 0.35) and np.isclose(s_neg[0, 0], 0.3) and s_unm[0, 0] == 0


def test_contradiction_normal_term_and_selection():
    probs = np.full((1, NUM_LABELS), 0.1)
    probs[0, EFF] = 0.8
    w = np.ones(NUM_LABELS)
    s = contradiction_score(_cands(make_states(No_Finding="POS"), make_states(Pleural_Effusion="POS")), probs, ACTIVE, w)
    assert np.isclose(s[0, 0], 0.8) and np.isclose(s[0, 1], 0.2)
    assert contradiction_select(s, theta=None).choice[0] == 1
    assert contradiction_select(s, theta=0.1).choice[0] == ABSTAIN
    assert contradiction_select(np.array([[0.2, 0.2]]), None).choice[0] == 0  # tie -> higher similarity


# --- rerank (B) ----------------------------------------------------------------------------------------
def test_zscore_zero_variance_and_k1():
    assert np.all(zscore(np.array([[0.5, 0.5, 0.5]])) == 0)
    assert np.all(zscore(np.array([[0.7]])) == 0)


def test_rerank_alpha1_equals_naive_and_k1_safe():
    rng = np.random.default_rng(0)
    sims = -np.sort(-rng.random((20, 5)), axis=1)
    S = rng.random((20, 5))
    assert np.array_equal(rerank_select(sims, S, 1.0).choice, naive_top1(sims).choice)
    one = rerank_select(sims[:, :1], S[:, :1], 0.5)
    assert np.all(one.choice == 0) and not np.isnan(one.extra["combined"]).any()


def test_rerank_constant_s_ranks_by_similarity_and_ties_go_to_earlier_rank():
    sims = np.array([[0.9, 0.8, 0.7]])
    assert rerank_select(sims, np.array([[0.4, 0.4, 0.4]]), 0.3).choice[0] == 0
    assert rerank_select(np.array([[0.5, 0.5]]), np.array([[0.1, 0.1]]), 0.5).choice[0] == 0
    assert rerank_select(sims, np.array([[0.9, 0.0, 0.9]]), 0.0).choice[0] == 1


# --- baselines -------------------------------------------------------------------------------------------
def test_example_f1_and_oracles():
    ref = np.stack([make_states(Cardiomegaly="POS"), make_states(No_Finding="POS")])
    lib = np.stack([make_states(No_Finding="POS"), make_states(Cardiomegaly="POS", Pleural_Effusion="POS"), make_states(Cardiomegaly="POS")])
    f1 = example_f1(ref == 1, lib == 1)
    assert np.isclose(f1[0, 2], 1.0) and np.isclose(f1[0, 1], 2 / 3)
    assert np.array_equal(oracle_indices(ref, lib, np.zeros((2, 3))), [2, 0])
    assert np.array_equal(oracle_at_k(ref, np.stack([lib[[1, 0]], lib[[1, 0]]])), [0, 1])


def test_constant_normal_picks_most_frequent_normal_text():
    st = np.stack([make_states(No_Finding="POS")] * 3 + [make_states(Cardiomegaly="POS")])
    texts = ["Lungs clear.", "Heart normal. Lungs clear.", "heart normal lungs clear", "Cardiomegaly."]
    assert constant_normal_index(texts, st) == 1


# --- injection -----------------------------------------------------------------------------------------
def test_injection_nested_deterministic_disjoint_and_k_preserved():
    uids = [str(i) for i in range(40)]
    m25, m50 = corrupted_mask(uids, 0.25, 3), corrupted_mask(uids, 0.5, 3)
    assert m25.sum() == 10 and m50.sum() == 20 and np.all(m50[m25])
    assert np.array_equal(m25, corrupted_mask(uids, 0.25, 3))
    rng = np.random.default_rng(0)
    lib_states = np.stack([make_states(No_Finding="POS")] * 5 + [make_states(Cardiomegaly="POS")] * 5 + [make_states(Pleural_Effusion="POS")] * 5)
    ref = np.stack([make_states(Cardiomegaly="POS") if i % 2 else make_states(No_Finding="POS") for i in range(40)])
    idx = rng.integers(0, 15, size=(40, 4))
    sims = -np.sort(-rng.random((40, 4)), axis=1)
    ni, ns, mask, inj = inject(idx, sims, uids, ref, lib_states, 0.5, 3)
    assert ni.shape == idx.shape and ns.shape == sims.shape
    for i in np.where(mask)[0]:
        assert ni[i, 0] == inj[i] and np.array_equal(ni[i, 1:], idx[i, :-1]) and ns[i, 0] == sims[i, 0]
        assert not ((lib_states[inj[i]] == 1) & (ref[i] == 1)).any() and (lib_states[inj[i]] == 1).any()
    assert np.array_equal(ni[~mask], idx[~mask])
    ni2, *_ = inject(idx, sims, uids, ref, lib_states, 0.5, 3)
    assert np.array_equal(ni, ni2)
    ni0, _, m0, _ = inject(idx, sims, uids, ref, lib_states, 0.0, 3)
    assert m0.sum() == 0 and np.array_equal(ni0, idx)
