import numpy as np
import pandas as pd
import pytest

from src.evaluation.bootstrap import bootstrap_metrics, bootstrap_weights, paired_difference, point_metrics
from src.evaluation.lexical import bleu_from_stats, bleu_stats, lexical_tokens, rouge_l
from src.evaluation.metrics import per_label_table, per_study_stats
from tests.conftest import make_states as S


def _run(out, ref, answered, out_text=None, ref_text=None, src=None):
    n = len(ref)
    out_text = out_text or ["the heart is normal ."] * n
    ref_text = ref_text or ["the heart is normal ."] * n
    return per_study_stats(np.stack(out), np.stack(ref), np.array(answered), out_text, ref_text, None if src is None else np.stack(src))


def test_hallucination_categories_hand_computed():
    out = [S(Cardiomegaly="POS", Pleural_Effusion="POS", Atelectasis="POS"), S(No_Finding="POS"), S(Edema="POS")]
    ref = [S(Cardiomegaly="POS", Pleural_Effusion="NEG", Atelectasis="UNC"), S(No_Finding="POS"), S(Pneumothorax="NEG")]
    m = point_metrics(_run(out, ref, [True, True, True]))
    # study 1: CM supported, EFF contradiction (X, U), ATL reference-uncertain (Q); study 3: EDEMA unmentioned (U, not X)
    assert m["n_out_pos"] == 4 and m["n_X"] == 1 and m["n_U"] == 2 and m["n_Q"] == 1 and m["n_strict"] == 3
    assert np.isclose(m["halluc_U_finding_rate"], 2 / 4) and np.isclose(m["halluc_X_finding_rate"], 1 / 4)
    assert np.isclose(m["halluc_U_study_rate_ans"], 2 / 3) and np.isclose(m["halluc_X_study_rate_ans"], 1 / 3)
    assert np.isclose(m["halluc_strict_study_rate_ans"], 2 / 3)


def test_x_subset_of_u_and_no_finding_not_a_finding():
    out = [S(No_Finding="POS")]
    ref = [S(Cardiomegaly="POS", No_Finding="NEG")]
    m = point_metrics(_run(out, ref, [True]))
    assert m["n_out_pos"] == 0 and m["n_U"] == 0  # "normal" is not a hallucinated finding
    assert m["micro_f1_14_ans"] == 0.0  # but clinical F1 penalises it


def test_clinical_micro_macro_hand_computed():
    out = [S(Cardiomegaly="POS"), S(Cardiomegaly="POS", Edema="POS"), S()]
    ref = [S(Cardiomegaly="POS"), S(Edema="POS"), S(Edema="POS")]
    st = _run(out, ref, [True, True, True])
    m = point_metrics(st)
    # CM: tp1 fp1 fn0 -> F1 2/3 ; Edema: tp1 fp0 fn1 -> F1 2/3 ; micro: tp2 fp1 fn1 -> 4/6
    assert np.isclose(m["micro_f1_14_ans"], 4 / 6) and np.isclose(m["macro_f1_14_ans"], 2 / 3)
    tab = per_label_table(st).set_index("label")
    assert tab.loc["Cardiomegaly", "fp"] == 1 and tab.loc["Edema", "fn"] == 1


def test_abstention_modes_and_coverage():
    out = [S(Cardiomegaly="POS"), S(Edema="POS")]
    ref = [S(Cardiomegaly="POS"), S(Edema="POS")]
    st = _run(out, ref, [True, False], out_text=["heart enlarged .", None], ref_text=["heart enlarged .", "edema ."])
    m = point_metrics(st)
    assert m["coverage"] == 0.5 and m["abstention_rate"] == 0.5
    assert m["micro_f1_14_ans"] == 1.0  # answered-only
    assert np.isclose(m["micro_f1_14_all"], 2 / 3)  # abstention = empty report -> FN for edema
    assert m["halluc_U_study_rate_ans"] == 0 and m["halluc_U_study_rate_all"] == 0
    assert m["rouge_l_ans"] == 1.0 and m["rouge_l_all"] == 0.5


def test_copied_equals_unsupported_for_verbatim_output():
    out = [S(Edema="POS"), S(Fracture="POS", Cardiomegaly="POS")]
    ref = [S(), S(Cardiomegaly="POS")]
    m = point_metrics(_run(out, ref, [True, True]))
    assert m["copied_equals_unsupported"] == 1.0 and np.isclose(m["copied_U_finding_rate"], m["halluc_U_finding_rate"])


def test_bootstrap_deterministic_and_paired_zero_for_identical():
    out = [S(Cardiomegaly="POS") if i % 3 else S(Edema="POS") for i in range(30)]
    ref = [S(Cardiomegaly="POS") for _ in range(30)]
    st = _run(out, ref, [True] * 30)
    W1, W2 = bootstrap_weights(30, 200, 42), bootstrap_weights(30, 200, 42)
    assert np.array_equal(W1, W2) and np.allclose(W1.sum(1), 30)
    b = bootstrap_metrics(st, W1)
    assert b["halluc_U_study_rate_ans"]["ci_low"] <= b["halluc_U_study_rate_ans"]["value"] <= b["halluc_U_study_rate_ans"]["ci_high"]
    d = paired_difference(st, st, W1, ["halluc_U_study_rate_ans", "micro_f1_14_ans"])
    assert d["micro_f1_14_ans"]["diff"] == 0 and d["micro_f1_14_ans"]["ci_low"] == 0 and d["micro_f1_14_ans"]["ci_high"] == 0


def test_lexical_identity_and_tokenisation():
    toks = lexical_tokens("The heart is normal. XXXX lungs, clear!")
    assert toks == ["the", "heart", "is", "normal", ".", "xxxx", "lungs", "clear"]
    st = bleu_stats(toks, toks)
    assert np.allclose(bleu_from_stats(st), 1.0, atol=1e-6)
    assert rouge_l(toks, toks) == pytest.approx(1.0)
    assert rouge_l([], toks) == 0.0


def test_bleu_rouge_match_pycocoevalcap():
    pytest.importorskip("pycocoevalcap")
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.rouge.rouge import Rouge

    hyps = ["the heart is normal in size . the lungs are clear .", "there is a small left pleural effusion .", "no acute disease ."]
    refs = ["heart size is normal . lungs are clear .", "small left effusion . no pneumothorax .", "no acute cardiopulmonary abnormality ."]
    gts = {i: [r] for i, r in enumerate(refs)}
    res = {i: [h] for i, h in enumerate(hyps)}
    coco_bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    coco_rouge, _ = Rouge().compute_score(gts, res)
    stats = sum(bleu_stats(h.split(), r.split()) for h, r in zip(hyps, refs, strict=True))
    ours = bleu_from_stats(stats)
    assert np.allclose(ours, coco_bleu, atol=1e-6)
    assert np.isclose(np.mean([rouge_l(h.split(), r.split()) for h, r in zip(hyps, refs, strict=True)]), coco_rouge, atol=1e-9)


def test_annotation_groups_disjoint_and_pooling_refused():
    from src.data.schema import LABELS
    from src.nlp.annotation import metrics_by_group, select_annotation_sample

    rng = np.random.default_rng(0)
    uids = [str(i) for i in range(300)]
    states = rng.choice([1.0, 0.0, np.nan], p=[0.05, 0.3, 0.65], size=(300, len(LABELS)))
    a = select_annotation_sample(uids, states, 35, 15, 0.05, 42)
    b = select_annotation_sample(uids, states, 35, 15, 0.05, 42)
    assert a.equals(b)
    s, e = set(a.loc[a.group == "S", "uid"]), set(a.loc[a.group == "E", "uid"])
    assert len(s) == 35 and len(e) == 15 and not (s & e)
    ann = a.copy()
    ann[LABELS] = states[[int(u) for u in a["uid"]]]
    pred = {u: states[int(u)] for u in uids}
    res = metrics_by_group(ann, pred, 3)
    assert set(res) == {"S", "E"} and res["S"]["summary"]["n_reports"] == 35
    assert (res["S"]["per_label"]["fp"] == 0).all()  # perfect agreement
    with pytest.raises(ValueError):
        metrics_by_group(ann, pred, 3, pool=True)


def test_annotation_parsing_rejects_invalid_values():
    from src.data.schema import LABELS
    from src.nlp.annotation import read_annotations

    row = {"uid": "1", "group": "S", **{lab: "UNM" for lab in LABELS}}
    bad = dict(row, uid="2", Cardiomegaly="maybe")
    df, problems = read_annotations(pd.DataFrame([row, bad]))
    assert df["uid"].tolist() == ["1"] and len(problems) == 1
