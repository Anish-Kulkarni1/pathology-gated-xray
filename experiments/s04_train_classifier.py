"""Stage 04: masked per-label logistic regression on frozen study embeddings (train), selection on val."""

from __future__ import annotations

import _common  # noqa: F401
import numpy as np
import pandas as pd

from src.data import access
from src.data.schema import LABELS
from src.pipeline import load_embeddings, load_labels, results, save_model, stage_logger
from src.utils.config import Config
from src.utils.io import save_csv, save_json, save_npy
from src.vision.classifier import MaskedMultiLabelLR, calibration_bins, make_targets

STAGE = "train_classifier"


def _fit(cfg: Config, mode: str, X_tr, S_tr, X_va, S_va) -> MaskedMultiLabelLR:
    c = cfg["classifier"]
    return MaskedMultiLabelLR(c["C_grid"], int(c["min_pos"]), int(c["min_neg"]), int(c["max_iter"]), mode, int(cfg["seed"])).fit(X_tr, S_tr, X_va, S_va)


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s04_classifier")
    _, S_tr = load_labels(cfg, "train", STAGE)
    _, S_va = load_labels(cfg, "val", STAGE)
    _, X_tr, _ = load_embeddings(cfg, "train", STAGE)
    _, X_va, _ = load_embeddings(cfg, "val", STAGE)
    min_auroc = float(cfg["classifier"]["min_val_auroc"])

    model = _fit(cfg, cfg["classifier"]["target_mode"], X_tr, S_tr, X_va, S_va)
    sha = save_model(cfg, model)
    probs_va = model.predict_proba(X_va)
    save_npy(probs_va, access.write_path(cfg, "probs", "val", "probs.npy"))
    summary = model.summary(min_auroc)
    save_csv(summary, results(cfg, "classifier", "per_label.csv"))

    # Calibration on val for trained labels (masked targets).
    y_va, m_va = make_targets(S_va, cfg["classifier"]["target_mode"])
    cal = []
    for j, lab in enumerate(LABELS):
        if not np.isnan(probs_va[:, j]).all() and m_va[:, j].sum() > 0:
            b = calibration_bins(y_va[m_va[:, j], j], probs_va[m_va[:, j], j])
            b.insert(0, "label", lab)
            cal.append(b)
    if cal:
        save_csv(pd.concat(cal), results(cfg, "classifier", "calibration_val.csv"))

    # Sensitivity variant (val only): UNM treated as NEG. Not used by the gate.
    alt = _fit(cfg, "unm_as_neg", X_tr, S_tr, X_va, S_va)
    save_csv(alt.summary(min_auroc), results(cfg, "classifier", "per_label_unm_as_neg_sensitivity.csv"))

    info = {"model_sha256": sha, "target_mode": cfg["classifier"]["target_mode"],
            "active_labels": [lab for lab, a in zip(LABELS, model.active_mask(min_auroc), strict=True) if a],
            "n_trained": int(sum(m.model is not None for m in model.models))}
    save_json(info, results(cfg, "classifier", "summary.json"))
    log.info("Classifier: %d labels trained; gate-active: %s", info["n_trained"], info["active_labels"])
    return info


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
