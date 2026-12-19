# Pathology-Gated Chest X-Ray Report Retrieval (IU X-Ray)

**Research question.** A chest X-ray retrieval system sometimes returns a historical radiology report that doesn't match the image. Can we reduce the resulting *retrieval-induced hallucinations* by filtering retrieved reports with pathology labels predicted from the image?

This is an experimental analysis. We do **not** assume gating helps, and a null or negative result is a valid outcome.

> **Status:** the full IU X-Ray experiment has been run once on the sealed test set (574 studies, frozen config `1dfa539a…`). Every number below is copied from [`results/full/RESULTS.md`](results/full/RESULTS.md), which is auto-generated from the saved result files. A post-run technical audit is in [`reports/postrun_audit.md`](reports/postrun_audit.md). Labeler validation against manual annotation is still **pending**.

## Results at a glance

| Condition (test, n = 574) | Coverage | Unsupported-finding study rate | Micro-F1 (14 labels, answered) |
|---|---|---|---|
| C1 naive top-1 | 1.000 | 0.289 [0.253, 0.328] | 0.433 [0.396, 0.472] |
| **C2 pathology hard gate** | **0.857** [0.829, 0.883] | **0.250** [0.212, 0.290] | **0.479** [0.437, 0.521] |
| A contradiction score / B rerank | 1.000 | 0.289 (identical to C1) | 0.433 (identical to C1) |
| B1 constant normal report | 1.000 | 0.000 | 0.528 |
| B3 oracle (test labels, upper bound) | 1.000 | 0.007 | 0.989 |

95% study-level bootstrap CIs in brackets. Source: `results/full/test/metrics.json`.

**How to read this:**
- **C2 lowers unsupported findings on the studies it answers** (paired Δ −0.039, 95% CI [−0.059, −0.021]), but it does so mainly by **abstaining on 14.3%** of studies. Counting abstentions as empty reports, micro-F1 is unchanged (0.433 → 0.438) and ROUGE-L falls.
- **A, B and oracle@K equal C1 by construction, not by a bug.** Validation tuning selected K = 1 for every condition, so they had a single candidate to choose from. The post-hoc sweep (descriptive only) shows real headroom with more candidates: oracle@K's unsupported rate falls to 0.148 at K = 3. See the audit.
- **B1 scores best on micro-F1 and has zero unsupported findings**, because IU X-Ray is dominated by normal studies and a normal report asserts no findings. These metrics reward silence; read them with coverage and per-label recall.
- **Under 50% injected mismatches** the gate rejects 43.9% of the planted reports: unsupported rate 0.396 for C2 against 0.503 for C1, at 70.9% coverage (`results/full/test/injection.csv`).
- Labels for training, gating and evaluation all come from the same rule-based labeler (see Limitations).


---

## Approach

| Component | What it is |
|---|---|
| Data | IU X-Ray, Kaggle release only. One study = one `uid`; all its views stay in one split. Study embedding: L2-normalise each view, average within each projection, re-normalise, average the available frontal/lateral representations, re-normalise. Excluded: 25 reports with empty findings and impression; 4 image files not in the projections CSV. **Never MIMIC-CXR.** |
| Vision | **Frozen** BiomedCLIP (`microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`, loaded via `open_clip`). Per-view embeddings are L2-normalised, averaged and re-normalised. |
| NLP | Rule-based CheXpert-14 labeler: sentence split → mention lexicon → NegEx-style negation (with pseudo-negations and clause terminators) → uncertainty → report aggregation (POS > UNC > NEG, else UNM). Normal-phrase rules are conservative and label-specific. `XXXX` is masked only inside the NLP copy. |
| Classifier | One logistic regression per label on standardised frozen study embeddings. Training is **masked**: definite POS/NEG only, UNC and UNM excluded. C is chosen per label by val log-loss. A label is gate-active only if its val AUROC ≥ 0.65. |
| Retrieval | FAISS `IndexFlatIP` (exact cosine) over a **TRAIN-only** library. Image→text, image→image and fused designs are compared on val. |
| Gating | **C2** hard gate with abstention, **A** weighted contradiction score, **B** similarity + pathology rerank. All are compared against **C1** naive top-1. |
| Generator | Returns the selected retrieved report **verbatim**. No trained decoder, no LLM rewriting. |

### Strategies (exact formulas in [reports/experiment_protocol.md](reports/experiment_protocol.md))

- **C2 hard gate.** A candidate is rejected if it states a definite positive finding whose predicted probability is below τ_pos, or if it claims a normal study while some pathology has probability above τ_abn. If every top-K candidate is rejected, the system **abstains** and returns no report. A rejected report is never returned.
- **A, contradiction score.** S(r) = Σ_c w_c[1{POS}(1−p_c) + 0.5·1{UNC}(1−p_c) + 1{NEG}p_c] + 1{normal}·max_c p_c, where w_c = max(0, 2·AUROC_c − 1). The system picks argmin S, and abstains if min S > θ.
- **B, rerank.** score = α·z(sim) − (1−α)·z(S), with z-scores guarded against zero variance (including K=1). B never abstains.

### Experimental conditions

- **Baselines:**
  - B1: constant normal report.
  - B2: random train report.
  - B3: oracle report chosen with **test reference labels**, a test-only upper bound. Oracle@K is reported as well.
- **Main conditions:**
  - C1: naive top-1.
  - C2: gated retrieval, plus alternatives A and B.
  - C3: controlled mismatch injection at 0%, 25% and 50% (evaluation only; nested and deterministic).
  - C4: K and threshold grids. These are tuned on **val**, then the configuration is **frozen** before the single test run.

### Metrics ([reports/metrics_definitions.md](reports/metrics_definitions.md))

- Clinical precision, recall, F1, micro-F1 and macro-F1 with per-class support.
- Hallucination, split into **explicit contradictions** (output POS, reference NEG) and **unsupported findings** (output POS, reference NEG or UNM, the primary definition). Reference-uncertain findings are counted separately, and a strict variant counts them as hallucinations.
- Abstention rate and coverage. Every metric is also computed over all studies, with an abstention treated as an empty report.
- BLEU-1..4 and ROUGE-L, reported as **lexical overlap only, not clinical correctness**.
- 95% study-level bootstrap CIs, plus a paired bootstrap for differences against C1.
- **Copied hallucinations equal unsupported findings by construction**, because the output *is* the retrieved report. They are not presented as separate evidence.

---

## Repository layout

```
configs/            default.yaml (full run), smoke.yaml (synthetic CPU test), frozen/ (frozen config + sha256 used for the test run)
src/data/           loader_kaggle, integrity checks, label-free splits, SplitGuard (test sealing), inspection
src/nlp/            sentences, vocab (lexicon + normal-phrase table), negation, uncertainty, labeler, mesh_map, annotation
src/vision/         frozen BiomedCLIP wrapper, cached embedding extraction, view aggregation, masked LR classifier
src/retrieval/      FAISS index, Retriever API, gating (C1/C2/A/B), baselines (B1–B3, oracle@K), mismatch injection
src/evaluation/     per-study sufficient statistics, metrics, BLEU/ROUGE-L, bootstrap, plots
experiments/        s00…s09 stage scripts + run_all.py
app/                RAD-AI Streamlit app (rad_ai.py, views/, radai/ data layer + case model); reads results/ and the private cache, never writes
notebooks/          colab_pipeline.ipynb (one-click)
tests/              123 CPU tests (synthetic data + committed aggregate results), including app tests
reports/            metrics definitions, protocol, limitations, error analysis, data licence, figures/
results/full/       aggregate CSV/JSON results of the test run + auto-generated RESULTS.md (no report text, no per-study rows)
annotations/        manual-validation instructions (the CSV itself lives on Drive)
scripts/            check_no_data.py (refuses dataset files / report text in git), export_demo_images.py (private demo images)
```

## RAD-AI app

**RAD-AI: Intelligent Chest X-ray Report Retrieval** is a Streamlit product built on the frozen pipeline. It is **an academic research prototype, not a medical device**, and must not be used for diagnosis or patient care.

```bash
pip install -r requirements.txt
```

```bash
streamlit run app/rad_ai.py
```

The workflow is **Analysis → Results → Report**: upload an X-ray, analyse it, compare naive and gated retrieval, then open the selected report and see why the gate accepted, re-selected or abstained. The navigation keeps the current study, so moving between pages loses nothing.

| Page | What it does | Needs |
|---|---|---|
| Analysis (home) | Drag-and-drop upload of 1–4 PNG/JPEG views of one study, with validation (unreadable, unsupported format, too small, duplicate, too many views), preview, projection per view, remove and clear. **Analyse X-ray** runs frozen BiomedCLIP → per-projection aggregation → the saved classifier → FAISS retrieval → the pathology gate. *Open a sample study* loads a saved validation case instead | private artifacts + BiomedCLIP weights (~800 MB, from the HF Hub on first use) |
| Results | The study beside its 14 pathology probabilities (sorted; likely / uncertain / unlikely against the gate thresholds; non-gate and unassessed findings marked), an outcome banner, and naive vs gated retrieval cards with similarity, agreeing findings, contradictions and the exact rejection reason. An out-of-distribution warning appears for images unlike the library | private artifacts |
| Report | The selected historical report verbatim (Findings, Impression, source report, similarity, pathology agreement), a *Why this report?* explanation, and expandable sections for the original naive retrieval, rejected candidates and the full candidate ranking. Abstention has its own clear state | private artifacts |
| Performance | Saved test results with 95% CIs: clinical precision/recall/F1, unsupported findings, contradictions, coverage and abstention, BLEU/ROUGE-L, 0/25/50% mismatch injection, per-label results, validation search, frozen configuration, dataset splits, and what each metric means | `results/full/` (committed) |
| About | Research question, pipeline, components, limitations and the medical disclaimer | repo files |

**Sample studies are genuine.** *Open a sample study* loads one of 12 validation studies, picked automatically to show each gate behaviour (mismatch rejected and re-selected, mismatch rejected with abstention, compatible report accepted). Each uses its cached BiomedCLIP embedding and the probabilities the pipeline saved (`probs/val_probs.npy`). Retrieval and gating run live through the pipeline's own code. Sample studies are labelled *saved predictions*, uploads *live analysis*. Test studies are never used.

**Candidates checked.** *Top 1 (evaluated)* is the frozen configuration that was tested. *Top 5* lets the gate move down the candidate list; it was only evaluated on validation, and the app says so whenever it is selected.

**Every number on screen is read from a saved file.** Nothing is recomputed, estimated or illustrative. **Live inference is gated:** it runs only if the classifier's sha256 matches the frozen config *and* it reproduces the saved validation probabilities (max |Δ| < 1e-6). The encoder runs in a separate process, which re-checks that it is frozen. If any check fails, the app shows why and makes no predictions.

**Private artifacts** are dataset-derived and never committed. The app reads them from `cache/real/` (override with `RADAI_PRIVATE_DIR=/path`), laid out as the pipeline's cache:
- `emb/{train_image,train_text,val_image}.npy`
- `splits/{train,val}_uids.txt`
- `labels/{train,val}_labels.parquet`
- `models/classifier.pkl`
- `probs/val_probs.npy`
- `data/studies.parquet` (report text and image filenames)

Copy them from `MyDrive/pgx/cache/` after a Colab run. Without them, Performance and About still work, and the other pages explain what is missing instead of showing predictions.

**Study images** are not bundled. To show X-rays for sample studies, export downsized copies into the private cache once, straight from the Kaggle archive (test images are never exported):

```bash
python scripts/export_demo_images.py --archive /path/to/archive.zip --private cache/real --splits val
```

![Analysis](reports/figures/app/analysis.jpg)

| Performance | About |
|---|---|
| ![Performance](reports/figures/app/performance.jpg) | ![About](reports/figures/app/about.jpg) |

Screenshots show aggregate results only. Pages with per-study images, labels or report text are not pictured.

## Dataset setup

1. Download **"Chest X-rays (Indiana University)"** (Kaggle, user `raddar`). It contains `indiana_reports.csv`, `indiana_projections.csv` and `images/images_normalized/`.
2. **Colab:** upload the zip to `MyDrive/pgx/data/archive.zip`. The notebook unzips it to local disk.
3. **Local:** unzip to `data/iu_xray/`, or set `PGX_DATA_ROOT=/path/to/unzipped`.
4. Run stage 00 and read `reports/dataset_inspection.md` **before** anything else. The loader's assumptions are validated there, and nothing about the files is hard-coded.

**Licence:** the Kaggle release is listed as CC BY-NC-ND 4.0 (please confirm on the dataset page; see [reports/data_license.md](reports/data_license.md)). This repository therefore never contains images, report text, uid lists or per-study derived files.

## Reproduce

**One click:** open `notebooks/colab_pipeline.ipynb` in Colab with a GPU runtime, set `REPO_URL`, then *Run all*.

**Locally (Python ≥ 3.10):**

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q
```

```bash
python experiments/run_all.py --config configs/smoke.yaml
```

```bash
python experiments/run_all.py --config configs/default.yaml --stages 00 01 02 03 04 05 06
```

```bash
python experiments/run_all.py --config configs/default.yaml --stages 07 08 09
```

- The smoke test needs no dataset and no model download. It uses synthetic, template-generated studies with label-structured synthetic embeddings, and finishes in well under a minute on CPU. Its numbers exercise the code paths only and say nothing about IU X-Ray.
- Stage 07 is the single test run. It needs the frozen config written by stage 06, and refuses a second run unless `--allow-rerun` is given (which is recorded).
- Embedding extraction is the only GPU step. It is cached under `PGX_CACHE_DIR`. On Colab, check it first with `python experiments/s03_extract_embeddings.py --subset 32`, which verifies dimension, unit norm, frozen state, run-to-run determinism and the cache round-trip.

### Dependencies

All are listed in [`requirements.txt`](requirements.txt) (Python ≥ 3.10):

| Group | Packages | Used for |
|---|---|---|
| Core | numpy, pandas, pyarrow, scikit-learn, pyyaml, matplotlib, tqdm | data, classifier, configs, static figures |
| Retrieval | faiss-cpu | exact inner-product search |
| Encoder | torch, open_clip_torch, transformers, pillow | loading frozen BiomedCLIP from the HF Hub (weights are not committed) |
| Metrics | pycocoevalcap | BLEU-1..4, ROUGE-L |
| App | streamlit, plotly | RAD-AI app |
| Tests | pytest | unit, integration and app tests |

**macOS note:** torch and faiss both bundle OpenMP. The pipeline never loads both in one process, because torch is imported only by the embedding stage (the app likewise runs the encoder in a subprocess). If you combine them in your own scripts and hit `OMP: Error #15`, run the embedding stage separately.

### Scientific safeguards built into the code

- **Split before labeling.** The split is a seeded random grouped split with no labels, so no stratification is used. Prevalence balance is checked afterwards.
- **SplitGuard.** Reading test labels, embeddings, probabilities or report text raises an error unless the stage is `test_eval` *and* a frozen config with a matching sha256 exists.
- **Pre-registered selection rule** for C2, A and B on val (documented in the docstring of `experiments/s06_tune_on_val.py`). The test-set threshold sweep is saved as `posthoc_sweep_DESCRIPTIVE_ONLY.csv` and is never used for selection.
- **Train-only retrieval library**, checked at construction time.
- **Mismatch injection** is used only to evaluate, never to train or tune.

### Traceability

| Claim | File |
|---|---|
| Test metrics and CIs, paired differences | `results/full/test/metrics.json`, `results/full/RESULTS.md` |
| Per-label results | `results/full/test/per_label/*.csv`, `results/full/test/label_distribution_test.csv` |
| Mismatch injection | `results/full/test/injection.csv` |
| Post-hoc K/threshold sweep (descriptive only) | `results/full/test/posthoc_sweep_DESCRIPTIVE_ONLY.csv` |
| Validation tuning grid and frozen choice | `results/full/tuning/val_grid.csv`, `configs/frozen/frozen_config.yaml` (+ `.sha256`) |
| Single test run record | `results/full/test/RUN_RECORD.json` |
| Classifier per-label AUROC and support | `results/full/classifier/per_label.csv` |
| Retrieval design choice and train-only audits | `results/full/retrieval/*.json`, `design_comparison_val.csv` |
| Dataset counts and exclusions | `results/full/dataset_summary.json`, `results/full/dataset_inspection.json` |
| Embedding checks | `results/full/embedding_info.json`, `results/full/embedding_subset_check.json` |
| Labeler validation status | `results/full/labeler/validation_status.json` |
| Figures | `reports/figures/fig*.png` (generated by stage 09) |

## Labeler validation

Stage 02 draws **50 train+val reports** (seed 42) and writes an annotation template to Drive:

- **Group S** (35, uniform) gives the population-representative estimate.
- **Group E** (15, enriched for rare labels) is for targeted error analysis only.

They are reported separately and never pooled. Until the student's annotations are filled in, the validation section reads **"pending manual annotation"**. See [annotations/README.md](annotations/README.md).

## Published reference (context only, not comparable)

R2Gen (Chen et al., *Generating Radiology Reports via Memory-driven Transformer*, EMNLP 2020) reports these IU X-Ray test results in Table 2 (full model, mean of 5 runs):

| Model | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L |
|---|---|---|---|---|---|---|
| R2Gen (published) | 0.470 | 0.304 | 0.219 | 0.165 | 0.187 | 0.371 |

**Not directly comparable** to our numbers, for four reasons:

- R2Gen uses its own 7:1:2 split.
- It uses two images per patient.
- It uses a trained generator.
- Its preprocessing and evaluation differ (we do not compute METEOR).

We make no claim of outperforming R2Gen. BLEU and ROUGE-L measure lexical overlap, not clinical correctness, so they say nothing about hallucination.

## Limitations

See [reports/limitations.md](reports/limitations.md). The main ones:

- **Circularity.** The same rule-based labeler produces training targets, gate inputs and evaluation labels. This is mitigated only partially, by the manual audit and by a MeSH-metadata robustness check.
- **Unsupported ≠ wrong.** "Unmentioned" findings may be real findings the radiologist left out.
- **Rare labels** have too few positives to gate.
- **Abstention** trades coverage for safety.
- **K = 1 at test.** Validation selected K = 1, so alternatives A and B were not effectively tested; any change would need a separately declared new run.
- **No patient ID.** Patient-level grouping relies on the collection being one study per patient, which can't be verified from the Kaggle files.
