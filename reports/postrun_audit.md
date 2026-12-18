# Post-run technical audit: full IU X-Ray run (`run_name: full`)

_Audit date: 2026-12-18. Audited artifacts were copied read-only from `MyDrive/pgx/` (cache, `repo_outputs/`). Stage 07 was **not** re-run; the frozen configuration and the original results were **not** modified. Every number below is either read from a saved artifact (file named) or recomputed from saved artifacts on the **validation** split only; recomputations are labelled._

## 1. Verdict

* The pipeline ran end to end on the real data with the intended components: frozen BiomedCLIP, a train-only FAISS library, masked logistic regression, a single recorded test run under a hash-verified frozen configuration.
* **C2 (hard gate) is the only alternative that differs from naive retrieval on test.** It lowers the unsupported-finding study rate on answered studies from 0.289 to 0.250 (paired Δ −0.039, 95% CI [−0.059, −0.021]) at 85.7% coverage.
* **A, B and oracle@K are identical to C1 by construction, not because of a crash or a silent code bug.** All three were frozen at K = 1. The per-study outputs choose the same train report as C1 for all 574 test studies.
* The validation grid shows why A and B ended up at K = 1. **With K > 1, both increase hallucination.** A validation-only re-analysis traces this to the design of the contradiction score: its "normal report" penalty dominates because the class-balanced classifier gives most studies a high maximum pathology probability. This is a methodological finding, to be reported as such. It is not grounds to change the frozen result.

## 2. Frozen configuration (`configs/frozen/frozen_config.yaml`)

| Item | Value | Source |
|---|---|---|
| sha256 | `1dfa539a082a248ea05a8d24e2ed3d482184fbd5919669d888d9230ffe987091` (recomputed, matches the sidecar) | `frozen_config.yaml.sha256` |
| Retrieval design | **image → image** (top-1 val micro-F1 0.461 vs 0.262 for image → text; fused λ ∈ {0.25, 0.5, 0.75}: 0.364 / 0.310 / 0.275) | `results/retrieval/design_comparison_val.csv` |
| `k_max` (candidates retrieved) | 20 | frozen config |
| C1 | K = 1 (fixed) | frozen config |
| C2 hard gate | **K = 1, τ_pos = 0.4, τ_abn = 0.9** (primary rule) | frozen config |
| A contradiction score | **K = 1**, θ = 2.880 (= 100th percentile of val min-score, i.e. never abstains) | frozen config |
| B rerank | **K = 1**, α = 0.0 (selected by max val micro-F1) | frozen config |
| Gate-active labels (9) | Enlarged Cardiomediastinum, Cardiomegaly, Lung Opacity, Lung Lesion, Edema, Consolidation, Pneumonia, Pleural Effusion, Fracture | frozen config |
| Not gate-active | No Finding (by design); Pneumothorax (val AUROC 0.388 < 0.65); Atelectasis (6 train negatives), Pleural Other (0 negatives), Support Devices (0 negatives): no classifier, too few definite negatives | `results/classifier/per_label.csv` |
| Classifier | per-label `LogisticRegression` on standardised 512-d study embeddings, `class_weight="balanced"`, masked targets (POS/NEG only), C chosen per label by val log-loss: C = 0.001 for No Finding, Cardiomegaly, Lung Opacity; 0.1 for Enlarged Cardiomediastinum; 0.01 for the rest. 11 of 14 labels trained. | `per_label.csv`, `summary.json` |
| Classifier sha256 | `891a152de5a4abc4…` (recomputed on the downloaded pickle; matches the frozen config) | frozen config `hashes.classifier` |
| Split manifest sha256 | `3cfd809917efb166…` (recomputed; matches). All three uid-list hashes recomputed and matching. | `cache/splits/manifest.json` |
| Gate constants | unc_weight 0.5, normal_weight 1.0 (fixed design constants, not tuned) | frozen config |

## 3. Why A, B and oracle@K equal C1

### 3.1 Did the algorithms execute? Yes.
The per-study test files contain the chosen library uid for every study. A, B and oracle@K choose the **same train report as C1 for all 574 test studies**, and C2 picks the same report whenever it answers (492 answered, 82 abstained). The validation grid (`results/tuning/val_grid.csv`) and the post-hoc test sweep (`results/test/posthoc_sweep_DESCRIPTIVE_ONLY.csv`) show A and B giving different outputs at every K > 1, so the code paths do run and do change selections.

### 3.2 Is K = 1 the explanation? Yes, by construction.
* **B** with K = 1 has one candidate. The z-scores of a single value are 0 (zero-variance guard), so the score is identical for every α, and B returns the top-1 candidate. All five val rows for B at K = 1 are identical to C1.
* **A** with K = 1 either returns the top-1 candidate or abstains. With θ at the 100th percentile it never abstains, so it equals C1.
* **oracle@K** in stage 07 uses **C2's frozen K** (`experiments/s07_run_test.py:88`, `k_or = params["C2"]["k"]`), which is 1. Oracle@1 can only choose the top-1 candidate, so it equals C1. The RESULTS table labels it "oracle@K" without stating K = 1, which is misleading.

### 3.3 Did validation select an identity configuration? Yes, legitimately, under the pre-registered rule.
* **B:** the rule is "highest val micro-F1". At every K > 1, F1 falls as α decreases, and at α = 1 it equals C1. The top F1 (0.4612) is therefore shared by all five K = 1 rows and all α = 1 rows. The first row in sort order (K = 1, α = 0) was chosen. This is an identity configuration.
* **A:** the rule is "lowest val unsupported rate, subject to coverage ≥ 0.8 and micro-F1 ≥ C1 − 0.02". Only three A rows are feasible, all at K = 1 (θ quantiles 0.90 / 0.95 / 1.00, with unsupported rates 0.291 / 0.286 / 0.275). The lowest is θ = q1.00, which never abstains, so it is identical to C1. Abstaining on the highest-score studies *raised* the unsupported rate among answered studies, so on validation the score is not aligned with hallucination at K = 1 either.
* Every A and B configuration with K > 1 had a **higher** val unsupported rate than C1 (0.275):

  | val, unsupported study rate (answered) | K=3 | K=5 | K=10 | K=20 |
  |---|---|---|---|---|
  | A (no abstention) | 0.479 | 0.606 | 0.706 | 0.726 |
  | B α=0.5 | 0.392 | 0.465 | 0.547 | 0.606 |

### 3.4 Implementation or configuration bugs?
* **No evidence of a code bug.** The audit independently re-ran the saved classifier, FAISS search and selection code on the saved val embeddings and reproduced the pipeline's own numbers exactly: C1 0.275, A K=3 0.479, A K=10 0.706, C2 frozen 0.232 at coverage 0.862.
* **Design issue (evidence from validation only).** The contradiction score adds `normal_weight × max_c p_c` to every report labelled normal. With `class_weight="balanced"`, predicted probabilities are inflated relative to prevalence. The table compares mean val probability with val POS prevalence for each active label:

  | Label | Mean val probability | Val POS prevalence |
  |---|---|---|
  | Cardiomegaly | 0.32 | 0.098 |
  | Lung Opacity | 0.42 | 0.146 |
  | Lung Lesion | 0.60 | 0.127 |
  | Fracture | 0.45 | 0.014 |

  The median study has a maximum active probability of 0.72, and 90% of val studies exceed 0.5. Normal reports therefore score worse than abnormal ones: the mean S over the top-10 candidates is 1.12 for normal reports and 0.71 for non-normal ones. A then walks away from normal reports and picks abnormal reports, which hallucinate.

  **Validation re-analysis** (recomputed from saved artifacts; not a test result and not part of the frozen protocol; stored in the private cache):

  | Config (val) | Chosen report labelled normal | Unsupported study rate | … on active labels | … on inactive labels |
  |---|---|---|---|---|
  | C1 | 0.639 | 0.275 | 0.244 | 0.087 |
  | A K=3 (frozen weights) | 0.382 | 0.479 | 0.425 | 0.134 |
  | A K=3, normal_weight = 0 | 0.716 | 0.209 | 0.162 | 0.085 |
  | A K=10 (frozen weights) | 0.087 | 0.706 | 0.610 | 0.167 |
  | A K=10, normal_weight = 0 | 0.706 | 0.213 | 0.155 | 0.089 |
  | A K=20 (frozen weights) | 0.016 | 0.726 | 0.594 | 0.192 |
  | A K=20, normal_weight = 0 | 0.728 | 0.176 | 0.124 | 0.075 |

  The normal_weight = 0 rows are an **exploratory, post-hoc** variant evaluated on the same validation data used for tuning, so they are optimistic. They must not be reported as a result. They show that the failure of A and B comes from this term and from probability calibration, rather than from re-ranking as such.
* **Second design issue:** inactive labels contribute nothing to the score. A report asserting Atelectasis or Support Devices, which have no classifier, looks contradiction-free.

### 3.5 Oracle headroom (post-hoc, descriptive only)
The post-hoc test sweep (`posthoc_sweep_DESCRIPTIVE_ONLY.csv`, labelled descriptive in the protocol and **not** used for selection) shows that the candidate pool contains much better reports than the top-1. The unsupported study rate is 0.289 for oracle@1 (= C1), 0.148 for oracle@3, 0.124 for oracle@5, 0.124 for oracle@10 and 0.106 for oracle@20. Oracle@K uses test reference labels and is an upper bound only.

## 4. Real ML pipeline verification

| Component | Status | Evidence |
|---|---|---|
| BiomedCLIP model | **Verified** | The embedding cache key `c65476d0acea49c5` was recomputed as sha256(`biomedclip` \| `hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` \| 256 \| sha256(studies.parquet))[:16] and matches. Weights are loaded via open_clip 4.3.0 on CUDA (`RUN_RECORD.json`). |
| Frozen encoder | Verified on the 32-study GPU check | `embedding_subset_check.json`: frozen_ok true, determinism max diff 0.0, cache round-trip 0.0 |
| Embedding dimension | 512 (image and text) | `embedding_info.json`; arrays (2678, 512), (574, 512), (574, 512) |
| Full extraction | Complete: 3,826 studies, 7,426 views; 2 of 3,826 reports truncated at 256 tokens (0.05%) | `embedding_info.json`, `raw_embeddings/c65476d0acea49c5/meta.json` |
| Saved study embeddings | train/val image+text in `cache/emb/`; test in `cache/sealed/emb/`; all rows unit-norm | Drive |
| Raw per-view embeddings | Present on Drive (`sealed/raw_embeddings/…/views.npy`, `texts.npy`); not downloaded for the audit | Drive listing |
| Logistic regression | 11 / 14 labels trained; saved val probabilities reproduced exactly from the saved pickle | `models/classifier.pkl`, `probs/val_probs.npy` |
| FAISS library | `IndexFlatIP` over 2,678 train studies; `library_equals_train_split` true; 0 val/test uids among 1,148 checked (design, tune and test audits) | `results/retrieval/library_audit_*.json` |
| FAISS index file | **Not persisted, by design.** It is rebuilt deterministically from train embeddings each stage; the audit JSONs record `ntotal`. | — |
| Validation tuning | 176 grid rows (C1 1, C2 125, A 25, B 25) | `results/tuning/val_grid.csv` |
| Frozen config hash | Verified (section 2) | — |
| Test run | **One run**, 2026-12-18T15:08:13, frozen sha `1dfa539a…`, `rerun: false`, n = 574 | `results/test/RUN_RECORD.json` |
| Code version of the run | `git_commit: unknown` (the code came from a zip bundle, not a git checkout) | `RUN_RECORD.json` |
| Labeler validation | **Pending.** No `labeler_validation_filled.csv`; the template exists on Drive. | `results/labeler/validation_status.json`, log |
| Data licence | Still unverified (`reports/data_license.md`) | — |

## 5. Data-leakage checks

### 5.1 Split integrity
* Split uid lists: hashes match the manifest; the lists are pairwise disjoint; the retrieval library is exactly the train split (section 4).

### 5.2 Near-duplicate image pairs (study-embedding cosine > 0.99)
Both test pairs were already flagged in `RESULTS.md`. No report text is shown below; only whether the normalised texts are identical.

| Test uid | Test files | Train uid | Train files | Cosine | Same report text | Train study is the rank-1 neighbour |
|---|---|---|---|---|---|---|
| 1694 | 1694_IM-0455-1001, -2001 (F+L) | 630 | 630_IM-2211-1001, -2001 (F+L) | 0.99050 | no | yes |
| 510 | 510_IM-2126-1001, -2001, -3001 (F+L+L) | 853 | 853_IM-2375-1001, -2001 (F+L) | 0.99113 | no | yes |

Validation, same check: 3 studies (1365 ↔ 641 at 0.99109 and ↔ 3989 at 0.99047; 2008 ↔ 1622 at 0.99149; 2063 ↔ 2152 at 0.99043). None has identical report text.

**Interpretation:**
* BiomedCLIP study embeddings are highly concentrated. Random train–train pairs have mean cosine 0.914 (5th–95th percentile 0.817–0.967). The test top-1 neighbour cosine has median 0.979 and 99th percentile 0.9888, and 72 test studies exceed 0.985.
* The two flagged pairs sit at the top of a continuous distribution, not in a separate cluster. Their image series numbers differ and their reports differ.
* There is **no evidence of duplicated images**, but this cannot be ruled out without pixel-level hashing, because the images are not available outside Colab.
* Impact: 2 of 574 test studies. Both have C1 outputs with zero unsupported findings, so excluding them could only raise C1's unsupported rate marginally.

### 5.3 Exact duplicate report text
142 test reports have an exact normalised duplicate in train (`metrics.json` hygiene). These are templated normal reports. This is expected for IU X-Ray and is not evidence of shared patients, but it does inflate lexical metrics for every retrieval condition alike.

## 6. Experimental limitations surfaced by the audit
1. A and B were not meaningfully tested: the frozen comparison is C1 vs C1. The report must say that **no A or B configuration beat C1 on validation**, so the pre-registered rule chose identity configurations.
2. The C2 benefit comes from **abstention**, not from re-ranking. At K = 1, C2 is a reject-or-abstain filter on the top-1 report. Walking further down the list (K > 1) helped less on val: the best feasible unsupported rate was 0.232 at K=1, 0.248 at K=3 and 0.265 at K=20. On the all-studies view, micro-F1 is essentially unchanged (0.433 → 0.438) and ROUGE-L drops (0.301 → 0.263).
3. Probability calibration (`class_weight="balanced"`) was not tuned for gating. The thresholds τ absorb some of this for C2; the A/B score does not.
4. 4 of 13 finding labels are invisible to the gate (Atelectasis, Pleural Other, Support Devices: no classifier; Pneumothorax: AUROC below the floor).
5. Rare labels: Enlarged Cardiomediastinum has 10 train / 2 val positives (its AUROC 0.98 rests on 2 cases), and Consolidation, Pneumonia, Fracture and Edema each have fewer than 15 val positives.
6. The same rule-based labeler produces training targets, gate inputs and evaluation labels. Manual validation is still pending.
7. The MeSH robustness check (C2 − C1: −0.036 [−0.055, −0.018]) agrees in direction, but MeSH is secondary metadata.

## 7. Recommended fixes (none applied to the frozen run)
1. **Reporting (do now, no re-run):**
   * Label oracle@K as **oracle@1 (K tied to C2)** and present the post-hoc oracle@3/5/10/20 sweep as descriptive headroom.
   * State that A and B equal C1 because validation selected K = 1 identity configurations.
2. **Code clarity (future runs):**
   * Evaluate oracle@K at `k_max`, or at each K, rather than C2's K.
   * Have the selection code flag "identity with C1" configurations explicitly.
   * Record the code-bundle sha256 in `RUN_RECORD.json`, since git_commit is unknown.
3. **Method (only as a new, separately pre-registered experiment, "v2"):**
   * Calibrate probabilities (e.g. no class weighting plus Platt/isotonic on a calibration split).
   * Treat `normal_weight` as a tuned parameter, or replace the normal term with a per-label check.
   * Add a penalty for claims on inactive labels.
   * Re-tune on validation, then run a **new** test evaluation, reported alongside (never replacing) the current frozen results. Each additional look at the test set is a multiple-comparison risk and must be disclosed.
4. **Leakage:** run a perceptual-hash check of the 2 test and 3 val pairs in Colab, where the images are available.
5. **Labeler:** complete the 50-report manual annotation, then run stage 08.
