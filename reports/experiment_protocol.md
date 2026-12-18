# Experiment protocol

The order is fixed. Each stage is `experiments/sNN_*.py`, and `experiments/run_all.py` runs them in sequence.

| # | Stage | Uses test? | Output |
|---|---|---|---|
| 00 | Inspect raw data (counts only, no labels) | counts only | `reports/dataset_inspection.md`, `results/dataset_inspection.json` |
| 01 | Load + integrity checks; **label-free** seeded random split by `uid` (70/15/15) | uids only | `cache/splits/*`, `results/manifest_hashes.json` |
| 02 | Rule labeler on all reports (test output written to `cache/sealed/`); annotation sample from train+val; MeSH comparison on train+val | written, not read | `results/labeler/*` |
| 03 | Frozen BiomedCLIP embeddings → study level (test written to sealed area) | written, not read | `results/embedding_info.json` |
| 04 | Masked per-label LR on train; C by val log-loss; gate-active labels by val AUROC ≥ 0.65 | no | `results/classifier/*` |
| 05 | Retrieval design on val: image→text vs image→image vs fused | no | `results/retrieval/*` |
| 06 | C4 grid on val, pre-registered selection rule → **freeze** config + sha256 | no | `configs/frozen/frozen_config.yaml(.sha256)`, `results/tuning/*` |
| 07 | **Single test run**: B1, B2, B3, oracle@K, C1, C2, A, B; C3 injection; paired bootstrap; post-hoc sweep (descriptive); hygiene; MeSH robustness | yes (once) | `results/test/*` |
| 08 | Labeler validation (only if the annotation CSV is filled) | no | `results/labeler/validation_*` |
| 09 | Figures + auto-generated `results/RESULTS.md` | – | `reports/figures/*` |

## Test sealing

`src/data/access.py` (the `SplitGuard`) is the only way to read per-split artifacts. A read of test labels, embeddings, probabilities or report text raises `SealedSplitError` unless both of these hold:

- the stage is `test_eval`, and
- `frozen_config.yaml` exists with a matching sha256 sidecar.

Further safeguards:

- Stage 06 refuses to overwrite a frozen config, and refuses `--force` once a test run is recorded.
- Stage 07 refuses a second run unless `--allow-rerun` is given, and every run is appended to `results/test/RUN_RECORD.json`.

## Split

- Uids are sorted, permuted with `numpy.random.default_rng(42)` and cut 70/15/15.
- **No label of any kind is used**, so no stratification is applied. Prevalence balance is checked descriptively afterwards.
- The retrieval library holds **train reports only**, during both tuning and testing. Validation reports are never added.

## Pre-registered selection rule (stage 06)

- **C2 (hard gate) and A (contradiction score).** Pick the lowest val study-level unsupported-finding rate (answered), subject to:
  - coverage ≥ 0.80, and
  - micro-F1(14, answered) ≥ C1 micro-F1 − 0.02.
  - Fallback 1: the highest-coverage config that still reduces the unsupported rate vs C1.
  - Fallback 2: the highest coverage overall, recorded as "no config reduced hallucination".
- **B (rerank, never abstains).** Pick the highest val micro-F1; ties go to the lower unsupported rate.
- **Grids:**
  - K ∈ {1,3,5,10,20}
  - τ_pos ∈ {0.05,0.1,0.2,0.3,0.4}
  - τ_abn ∈ {0.5,…,0.9}
  - θ = quantiles {0.5,0.75,0.9,0.95,1.0} of val min-S
  - α ∈ {0,0.25,0.5,0.75,1}

## Strategies

Notation: p_c is the predicted image probability and y_r(c) is the labeler state of candidate r. Only *active* labels are used, i.e. validated classifiers, never No Finding.

- **C1, naive:** return the top-1 retrieved report.
- **C2, hard gate:** walk the top-K in similarity order and return the first candidate that is not rejected. Reject a candidate if either rule fires:
  1. ∃c: y_r(c)=POS and p_c < τ_pos.
  2. r is normal (No Finding POS) and some active pathology (not Support Devices) has p_c > τ_abn.

  If all K are rejected, **abstain** and return no report. UNC candidate claims are ignored by the hard gate.
- **A, contradiction score:**
  - S(r) = Σ_c w_c [1{POS}(1−p_c) + 0.5·1{UNC}(1−p_c) + 1{NEG}p_c] + 1{normal}·max_c p_c
  - w_c = max(0, (AUROC_c − 0.5)/0.5).
  - Pick argmin S, with ties going to the higher similarity. Abstain if min S > θ.
- **B, rerank:**
  - score = α·z(sim) − (1−α)·z(S), with z-scores taken within the K candidates.
  - z = 0 when the standard deviation is ≤ 1e-8. This covers K=1 and ties.
  - Ties go to the earlier rank. B never abstains.

## Baselines

- **B1, constant normal:** the most frequent normalised No-Finding-POS train report text, returned for every study.
- **B2, random:** one uniformly random train report per study, seeded per uid.
- **B3, oracle (test-only upper bound):** the train report maximising example-level F1 against the *reference labels*. Ties go to the highest retrieval score.
- **Oracle@K:** the same selection, restricted to the retrieved top-K. It shows how much any gate could gain from the candidates it actually sees. Both B3 and oracle@K use test reference labels and are not achievable.

## C3: controlled mismatch injection (evaluation only)

1. Sort the test uids. A single permutation (`rng_for(seed, "inject_perm")`) selects the first ⌈ρN⌉ studies for ρ ∈ {0, 0.25, 0.5}. The 25% set is therefore contained in the 50% set, and all conditions share the corrupted studies.
2. For each corrupted study, draw one report uniformly (`rng_for(seed, "inject", uid)`) from train reports whose definite-POS set (14 labels) is **non-empty and disjoint from the reference POS set**. This covers normal↔abnormal swaps as well as wrong-disease reports.
3. Insert that report at **rank 1** with similarity equal to the original top-1 score. Shift the other candidates down and truncate to K.
4. Report the hallucination and coverage of C1/C2/A/B, plus the rate at which the injected report is returned. For C2, also report the rate at which it is rejected.

Reference labels are used **only** to construct this stress test. Injection is never used for training, threshold tuning or model selection.

## C4: K and thresholds

- C4 is tuned on val (stage 06).
- The same grid is re-run on test in stage 07, but only as a **descriptive, post-hoc** sensitivity table. It is saved as `posthoc_sweep_DESCRIPTIVE_ONLY.csv` and is never used to choose a configuration.
