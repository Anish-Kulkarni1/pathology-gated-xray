"""Stage 05: compare retrieval designs on VAL (top-1 report): image->text, image->image, fused."""

from __future__ import annotations

import _common  # noqa: F401
import pandas as pd

from src.data.splits import SPLITS  # noqa: F401
from src.evaluation.bootstrap import point_metrics
from src.evaluation.metrics import per_study_stats
from src.pipeline import held_out_uids, build_library, cache, load_embeddings, load_labels, load_split_studies, results, selection_outputs, split_uids, stage_logger
from src.retrieval.gating import naive_top1
from src.retrieval.retriever import Retriever
from src.utils.config import Config
from src.utils.io import save_csv, save_json

STAGE = "retrieval_design"


def main(cfg: Config) -> dict:
    log = stage_logger(cfg, "s05_design")
    lib = build_library(cfg, STAGE)
    _, ref_states = load_labels(cfg, "val", STAGE)
    _, q_img, _ = load_embeddings(cfg, "val", STAGE)
    ref_text = load_split_studies(cfg, "val", STAGE)["report_text"].tolist()
    train = split_uids(cfg, "train")

    variants = [("image_to_text", None), ("image_to_image", None)] + [("fused", lam) for lam in cfg["retrieval"]["fused_lambdas"]]
    rows = []
    for design, lam in variants:
        r = Retriever(lib, design, fused_lambda=lam if lam is not None else 0.5, train_uids=train, held_out_uids=held_out_uids(cfg))
        idx, sims = r.topk(q_img, 1)
        out_states, out_text, answered, _ = selection_outputs(lib, idx, naive_top1(sims).choice)
        m = point_metrics(per_study_stats(out_states, ref_states, answered, out_text, ref_text))
        rows.append({"design": design, "fused_lambda": lam, "micro_f1_14": m["micro_f1_14_ans"], "macro_f1_14": m["macro_f1_14_ans"],
                     "unsupported_study_rate": m["halluc_U_study_rate_ans"], "rouge_l": m["rouge_l_ans"], "bleu4": m["bleu4_ans"],
                     "mean_top1_score": float(sims.mean())})
    df = pd.DataFrame(rows)
    save_json(r.audit(), results(cfg, "retrieval", "library_audit_design.json"))
    save_csv(df, results(cfg, "retrieval", "design_comparison_val.csv"))
    best = df.sort_values(["micro_f1_14", "rouge_l"], ascending=False).iloc[0]
    choice = {"design": str(best["design"]), "fused_lambda": None if pd.isna(best["fused_lambda"]) else float(best["fused_lambda"]),
              "selection_rule": "max val clinical micro-F1 (14 labels) of top-1 report; tie-break ROUGE-L"}
    out = cache(cfg) / "tuning" / "retrieval_design.json"
    save_json(choice, out)
    save_json(choice, results(cfg, "retrieval", "design_choice.json"))
    log.info("Retrieval design comparison:\n%s\nChosen: %s", df.to_string(index=False), choice)
    return choice


if __name__ == "__main__":
    main(_common.setup(_common.parse_args(__doc__)))
