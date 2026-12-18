import numpy as np
import pytest

from src.data.schema import LABEL_INDEX, NUM_LABELS
from src.vision.classifier import MaskedMultiLabelLR, make_targets


def test_frozen_encoder_has_no_trainable_params_and_eval_mode():
    torch = pytest.importorskip("torch")
    from src.vision.biomedclip import assert_frozen, freeze

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.1))
    model.train()
    with pytest.raises(AssertionError):
        assert_frozen(model)
    freeze(model)
    assert_frozen(model)
    assert not model.training and all(not p.requires_grad for p in model.parameters())


def test_masked_targets_exclude_unc_and_unm():
    s = np.array([[1.0], [0.0], [-1.0], [np.nan]])
    y, m = make_targets(s, "masked")
    assert m[:, 0].tolist() == [True, True, False, False] and y[:2, 0].tolist() == [1, 0]
    _, m2 = make_targets(s, "unm_as_neg")
    assert m2[:, 0].tolist() == [True, True, False, True]


def test_classifier_marks_low_support_labels_inactive_and_learns_signal():
    rng = np.random.default_rng(0)
    n, d = 400, 16
    X = rng.normal(size=(n, d))
    S = np.full((n, NUM_LABELS), np.nan)
    cm = LABEL_INDEX["Cardiomegaly"]
    y = (X[:, 0] > 0).astype(float)
    S[:, cm] = y
    S[:3, LABEL_INDEX["Fracture"]] = 1.0  # too few
    S[3:50, LABEL_INDEX["Fracture"]] = 0.0
    clf = MaskedMultiLabelLR([0.01, 0.1, 1.0], 10, 10, 1000, "masked", 0).fit(X[:300], S[:300], X[300:], S[300:])
    summ = clf.summary(0.65).set_index("label")
    assert summ.loc["Cardiomegaly", "gate_active"] and summ.loc["Cardiomegaly", "val_auroc"] > 0.9
    assert not summ.loc["Fracture", "gate_active"] and "insufficient" in summ.loc["Fracture", "status"]
    p = clf.predict_proba(X[300:])
    assert np.isnan(p[:, LABEL_INDEX["Fracture"]]).all()
    # probabilities must not be compressed towards 0.5 (gate thresholds act on them)
    assert p[:, cm].min() < 0.1 and p[:, cm].max() > 0.9
    w = clf.reliability_weights()
    assert w[cm] > 0.8 and w[LABEL_INDEX["Fracture"]] == 0
