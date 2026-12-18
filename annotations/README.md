# Manual labeler validation (50 reports)

Stage 02 writes the template to `<cache>/annotations/labeler_validation_template.csv`. On Colab that is `MyDrive/pgx/cache/annotations/`. The CSV contains report text, so it is **gitignored and must never be committed**.

## Sampling design (seed 42, train+val reports only, never test)

| Group | n | How selected | Use |
|---|---|---|---|
| **S** | 35 | uniform random sample of all train+val reports | **primary, population-representative** precision/recall estimates (Wilson 95% CIs) |
| **E** | 15 | uniform sample of the remaining train+val reports where the labeler predicts POS/UNC for a rare label (prevalence < 5%) | **targeted error analysis only**; biased by design |

S and E are reported **separately** and are never pooled or reweighted. E's sampling frame overlaps S's, so the two are not mutually exclusive strata.

## How to annotate

1. Copy the template to `labeler_validation_filled.csv` in the same folder.
2. For each row, read `report_text` and fill **every** one of the 14 label columns with exactly one of:
   - `POS`: definite positive
   - `NEG`: explicitly negated
   - `UNC`: hedged or uncertain ("possible", "cannot be excluded", "likely")
   - `UNM`: not mentioned
3. Annotate independently. Do **not** look at the labeler's output first.
4. Derive `No Finding` with the labeler's rule:
   - POS when no pathology (Support Devices excluded) is POS or UNC, *and* the report says something explicitly normal or negative.
   - NEG when any pathology is POS or UNC.
   - Otherwise UNM.
5. Use `notes` for ambiguous cases.
6. Run `python experiments/s08_validate_labeler.py --config configs/default.yaml`.

A row with any empty or invalid cell is skipped and listed in `results/labeler/validation_status.json`.
