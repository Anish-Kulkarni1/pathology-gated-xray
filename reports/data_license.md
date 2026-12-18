# Data licence and redistribution policy

- **Dataset:** "Chest X-rays (Indiana University)" on Kaggle (raddar). It is derived from the OpenI Indiana University chest X-ray collection (Demner-Fushman et al., JAMIA 2016).
- **Licence:** the Kaggle release is listed as **CC BY-NC-ND 4.0**. *Verification status:* our automated check could not read the Kaggle page (it is rendered client-side). **Confirm the licence on the dataset page before publishing**, and record the date checked here: `____`.

## What this repository does and does not contain

| Item | In public repo? |
|---|---|
| Source code, configs, tests, docs | yes |
| Split procedure + seed + sha256 of uid lists | yes (anyone can regenerate and verify the splits) |
| Aggregate metrics (per condition, per label), figures | yes |
| Images, report text, CSVs | **no** |
| Split uid lists, label matrices, per-study outputs, embeddings, model weights | **no** (kept in Google Drive `MyDrive/pgx/cache/`) |
| Annotation CSV (contains report text) | **no** |
| The B1 constant-normal report text | **no** (only its label vector and a uid hash) |
| Error-analysis examples | only counts and synthetic or paraphrased sentences |

These rules are enforced by `.gitignore` and `scripts/check_no_data.py`, which refuses files over 1 MB and any tracked CSV/JSON containing report-text columns.
