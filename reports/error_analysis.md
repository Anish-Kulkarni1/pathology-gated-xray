# Error analysis

_Status: **pending**. This file is filled in only after the frozen test run (stage 07) and the manual annotation (stage 08)._

## Data-sharing rule

The IU X-Ray release is redistributed under a licence that does not permit sharing derivatives (CC BY-NC-ND 4.0, as listed for the Kaggle release; see `data_license.md`). This document therefore contains:

- **counts** by label and error type, taken from `results/` files, and
- **synthetic, paraphrased illustrations** written by us and marked *[illustrative, not from the dataset]*.

No source report excerpts are included unless redistribution permission has been confirmed.

## Planned sections

1. **Labeler errors:** Group S (population estimate) and Group E (targeted sample), reported separately. Counts of FP, FN, negation errors and uncertainty errors per label, plus the main failure patterns. Example: *[illustrative]* "no change in the small effusion" mis-scoped as a negation.
2. **Hallucinations retained by the gate:** C2 outputs with |U| ≥ 1, split into:
   - (a) the label was gate-inactive,
   - (b) the probability was above τ_pos, or
   - (c) labeler disagreement between source and reference.
3. **Abstentions:** which rule fired (rule 1 vs rule 2), and which labels drove the rejections.
4. **Injection survivors:** injected reports that were not rejected, and why.
5. **De-identification effects:** how often `[DEID]` falls near a mention, and whether those mentions are over-represented among errors.
