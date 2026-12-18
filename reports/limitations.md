# Limitations

These limitations are written before results exist. Any result-specific limitations will be added after the test run and labelled as such.

## 1. Weak labels and circular evaluation (main limitation)

One rule-based labeler does three jobs:

- it provides the classifier's training targets,
- it tells the gate what each candidate report claims, and
- it scores outputs against references.

As a result, systematic labeler errors are **shared across training, gating and evaluation**. A missed negation, for example, can make a contradiction invisible to both the gate and the metric. Two mitigations are in place, and neither removes the problem:

- a 50-report manual audit (§3), and
- a secondary re-scoring with the Kaggle MeSH metadata (§4).

Clinical metrics here mean "agreement with this labeler", not radiologist-level correctness.

## 2. Label semantics

- **Unmentioned ≠ negative.** IU reports are short and templated, and most labels are never mentioned. The primary classifier masks UNM and UNC targets, so some labels have few explicit negatives. A UNM-as-NEG variant is reported as a sensitivity check only.
- **Unsupported findings (U) include omissions by the reference radiologist.** U is therefore an upper-leaning hallucination estimate. Explicit contradictions (X) are the conservative counterpart.
- **No Finding is derived, not observed.** It covers only the 14 CheXpert categories, so a report describing, say, hyperinflation or degenerative spine change can still be "No Finding POS".
- **Category mapping choices.** Calcified granulomas count as Lung Lesion, following the vocabulary in `src/nlp/vocab.py`. Other reasonable mappings exist.
- **Masked text.** `XXXX` de-identification sometimes hides the key word (e.g. "XXXX opacity"). Such mentions are flagged in the traces and counted in `results/labeler/deid_near_mentions.json`.

## 3. Manual validation

- Group S has only 35 reports, so its Wilson CIs are wide. Rare labels may have no gold positives at all, in which case F1 is reported as "insufficient support".
- Group E is selected using labeler output. Its metrics are biased by design, are used only for error analysis, and are never pooled with S.
- A single annotator (the student) did all the annotation, so no inter-annotator agreement is available.

## 4. MeSH / Problems metadata

- The release distributes these fields, but their provenance in the Kaggle version is not documented on the files. The JAMIA abstract says the authors "coded the key findings", which is consistent with manual coding. We do not claim more than that.
- The metadata has no negation or uncertainty distinction, and its vocabulary maps to CheXpert only partially (unmapped terms are listed).
- It is used **only** as a secondary comparison, never as ground truth.

## 5. Patient-level grouping

- The collection is described as one study per patient: the JAMIA abstract refers to 3,996 reports and 3,996 patients, and R2Gen Table 1 shows equal patient and report counts. The Kaggle release exposes no patient ID, so this cannot be verified from the files.
- **Confirmed on the real files (stage 00, 2026-12-17):** the only identifier column in either CSV is `uid`; there is no patient, subject or accession column.
- Splits are therefore grouped by study uid, and every view of a study is kept in the same split. Residual cross-split patient overlap is considered small and cannot be verified.
- Exact-duplicate report texts across splits are common for templated normal reports. They are reported, but they are not evidence of shared patients.

## 5b. Excluded data

- 25 studies whose findings and impression are both empty are excluded (no reference text to label or evaluate). The count is recorded in `reports/dataset_inspection.md`, `reports/dataset_summary.md` and the split manifest.
- 4 image files present in `images_normalized/` are not listed in `indiana_projections.csv`. The CSV is the only source of the uid-to-projection link, so no valid study mapping exists and they are excluded. Their file names, the uid suggested by each name, and whether each is a byte-identical copy of a listed image are recorded in `reports/dataset_inspection.md`.
- Studies with only one projection are kept (on the real data: 295 frontal-only, 151 lateral-only before exclusions). Lateral-only studies have no frontal view, so their image representation differs in kind from the majority; this is a possible source of weaker classifier and retrieval performance on that subset.

## 6. Models

- BiomedCLIP is frozen, and was not pretrained to align IU X-ray images with IU report text specifically. Zero-shot image→text retrieval may be weak, which is why the retrieval design is chosen on val.
- Logistic regression on a single frozen embedding has limited capacity. Rare labels have few positives (Pneumothorax, Fracture and Pleural Other in particular). Labels without enough support, or with val AUROC < 0.65, are excluded from gating, so the gate cannot protect against hallucinations of those labels.
- Classifier probabilities come from class-balanced logistic regression. They are not calibrated to IU prevalence. Gate thresholds are tuned on val, which absorbs monotone miscalibration but not label-specific miscalibration.

## 7. Experimental design

- The generator returns retrieved reports verbatim, so "copied hallucination" equals "unsupported finding" by construction. The study cannot distinguish copying from generation.
- **Abstention trades coverage for safety.** Answered-only metrics are not comparable across conditions with different coverage. Read them together with coverage and with the all-studies metrics.
- The injection stress test uses reference labels to pick mismatches that are maximally wrong. Real retrieval errors are often subtler, so injected-mismatch rejection rates are likely optimistic relative to natural errors.
- There is one split and one seed. CIs reflect test-set sampling variability only, not variability over splits or training seeds.

## 8. Comparison with published work

The R2Gen IU X-Ray numbers are context only. R2Gen used a different split (7:1:2, from its own preprocessing), two images per patient, a trained generator and different text preprocessing. **No claim of outperforming R2Gen is made.**
