# Metric definitions

These definitions were fixed before any experiment was run. They are implemented in `src/evaluation/metrics.py` and `src/evaluation/lexical.py`, and checked by hand-computed unit tests in `tests/test_metrics.py`.

## Notation

- There are *N* test studies, indexed by *i*. *A* ⊆ {1..N} is the set of **answered** (non-abstained) studies.
- The rule-based labeler maps a report to a state per label: POS, NEG, UNC (uncertain) or UNM (unmentioned).
- *P_i^out* is the set of definite-POS labels of the output report, and *P_i^ref* is the same for the reference report. *ref_i(c)* is the reference state of label *c*.
- **Label sets.**
  - Clinical metrics use all **14** CheXpert labels. A 13-label variant without No Finding is also reported.
  - Hallucination metrics use the **13 finding labels**. *No Finding* is excluded because "normal" is not a finding. A wrong "normal" output is still penalised by clinical recall.

## Coverage and abstention

- coverage = |A| / N
- abstention rate = 1 − coverage

Every metric is reported in two modes, so that abstaining cannot game it:

- **answered** (`_ans`): computed over *A* only, always shown next to coverage.
- **all** (`_all`): computed over all *N*, with an abstention treated as an *empty report* (no POS labels, empty text).

## Clinical precision / recall / F1

For label *c*, counts run over the studies in the chosen mode:

- TP_c = #{i : c ∈ P_i^out ∧ c ∈ P_i^ref}
- FP_c = #{i : c ∈ P_i^out ∧ c ∉ P_i^ref}
- FN_c = #{i : c ∉ P_i^out ∧ c ∈ P_i^ref}

From these:

- P_c = TP_c/(TP_c+FP_c)
- R_c = TP_c/(TP_c+FN_c)
- F1_c = 2TP_c/(2TP_c+FP_c+FN_c)
- **Micro-F1** = 2ΣTP/(2ΣTP+ΣFP+ΣFN)
- **Macro-F1** = the mean of F1_c over labels with reference support > 0

Per-class support is always reported. Labels with fewer than 10 test positives are flagged as rare.

## Hallucination

For an output-positive finding *c* ∈ *P_i^out* (13 finding labels):

| Set | Definition | Role |
|---|---|---|
| **X_i** explicit contradiction | ref_i(c) = NEG | conservative signal |
| **U_i** unsupported finding | ref_i(c) ∈ {NEG, UNM} | **primary**: "a definite positive finding absent from the reference" |
| **Q_i** reference-uncertain | ref_i(c) = UNC | reported separately |
| strict | U_i ∪ Q_i | sensitivity analysis |

X ⊆ U by definition. U also counts findings that the reference simply does not mention. Some of those may be real findings the radiologist did not dictate, so U is an upper-leaning estimate.

For each of X, U and U∪Q:

- **finding-level rate** = Σ_i |·_i| / Σ_i |P_i^out|
- **study-level rate** = #{i ∈ A : |·_i| ≥ 1} / |A| (answered mode), or the same count divided by N (all mode)

## Copied-hallucination subset

C_i = U_i ∩ P_i^src, where *src* is the retrieved source report. **The generator returns the retrieved report verbatim, so P^out = P^src and C_i = U_i identically by construction.** The copied subset is reported for completeness. It is **not independent evidence**, and a unit test asserts the equality.

## Lexical overlap (not clinical correctness)

- **Tokenisation:** lower-case, punctuation removed except sentence periods (kept as tokens), as in R2Gen. `XXXX` de-identification tokens are kept, as they are in the canonical text.
- **BLEU-1..4:** corpus-level, single reference, with the same smoothing constants and brevity penalty as `pycocoevalcap`. The unit test cross-checks against pycocoevalcap to 1e-6.
- **ROUGE-L:** LCS F-measure with β = 1.2, averaged over studies, matching pycocoevalcap.

BLEU and ROUGE-L measure **word overlap**. A report can score well on them while making the opposite clinical claim ("no effusion" vs "effusion").

## Uncertainty

- **Study-level bootstrap:** 1000 resamples (multinomial weights over test studies, seed 42), with percentile 95% CIs.
- Every metric is a function of per-study sums, so each replicate is computed exactly.
- **Paired comparisons** (C2/A/B minus C1) use *identical* resamples, because all conditions share the same test studies.
- Differences in answered-mode metrics between conditions with different coverage compare different subsets. They must be read together with Δcoverage and with the all-mode metrics.

## Labeler validation (manual annotation)

- Group S is the population-representative audit (uniform, n=35). Group E is the targeted error-analysis sample (enriched, n=15). **They are reported separately and never pooled or reweighted.**
- Per label: POS-class precision, recall (Wilson 95% CI) and F1, the last only when gold support ≥ 3.
- Also reported: support, FP, FN, negation errors (gold NEG ↔ predicted POS), uncertainty errors (gold UNC ↔ predicted POS/NEG), and a 4×4 state confusion matrix.
