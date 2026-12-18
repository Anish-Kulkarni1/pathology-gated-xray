"""Generate notebooks/colab_pipeline.ipynb.

Cells are plain Python (no ``!`` magics) so they can also be executed locally for testing
(``tests``-style dry run with a fake archive; see scripts/dry_run_notebook.py).
"""

from __future__ import annotations

import json
from pathlib import Path

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# Pathology-gated chest X-ray retrieval (IU X-Ray): Colab pipeline

**Current mode: inspection + data preparation.** *Runtime → Run all* mounts Drive, copies and extracts the archive locally,
verifies the CSVs and image folder, runs **stage 00** (inspection), then **stages 01-02** (exclusions, label-free study split,
rule-based labeling, 50-report annotation template; skipped when already current) and **stage 02b** (dataset summary),
verifies every output, saves to Drive, and **stops**.
No BiomedCLIP download, no embeddings, no classifier, no retrieval experiments. A GPU runtime is not needed for this part.

Expected Drive layout: `MyDrive/pgx/data/archive.zip`.
Nothing dataset-derived is ever written to git; inspection outputs are aggregate counts only.
""")

code("""
# ---- Settings ----------------------------------------------------------------------------------
DRIVE_ROOT = "/content/drive/MyDrive/pgx"             # project folder on Google Drive
ZIP_ON_DRIVE = f"{DRIVE_ROOT}/data/archive.zip"       # uploaded Kaggle archive
LOCAL_ZIP = "/content/archive.zip"                    # local copy (extraction from Drive is slow)
EXTRACT_DIR = "/content/iu_xray"                      # local extraction target
REPO_DIR = "/content/pathology-gated-xray"
REPO_URL = ""                                         # e.g. "https://github.com/<user>/pathology-gated-xray.git"
CODE_ZIP_ON_DRIVE = f"{DRIVE_ROOT}/code/pathology-gated-xray.zip"   # fallback if REPO_URL is empty
DELETE_LOCAL_ZIP_AFTER_EXTRACT = True                 # frees disk space once extraction is verified
RUN_PREP = True                                       # stages 01-02: splits, dataset summary, labels, annotation template (CPU)
RUN_EXPERIMENTS = False                               # keep False: embeddings and experiments stay disabled
EXPECTED_CODE_VERSION = "0.4.0"                       # must match src/version.py in the code bundle
FORCE_PREP = False                                    # True re-runs stages 01-02 even when their outputs are current
""")

md("## 1. Mount Google Drive")
code("""
import os
try:
    from google.colab import drive
    drive.mount("/content/drive")
except ImportError:
    print("Not running on Colab: skipping drive.mount (local dry run).")
assert os.path.isdir(DRIVE_ROOT), f"Drive folder not found: {DRIVE_ROOT}"
print("Drive OK:", DRIVE_ROOT)
""")

md("## 2. Locate the uploaded archive")
code("""
import glob
if not os.path.isfile(ZIP_ON_DRIVE):
    print("Expected archive not found. Contents of the data folder:")
    for p in sorted(glob.glob(f"{DRIVE_ROOT}/data/*")):
        print("  ", p, os.path.getsize(p) if os.path.isfile(p) else "(dir)")
    raise FileNotFoundError(ZIP_ON_DRIVE)
ZIP_BYTES = os.path.getsize(ZIP_ON_DRIVE)
print(f"Found {ZIP_ON_DRIVE}: {ZIP_BYTES / 1e9:.2f} GB")
""")

md("## 3. Check available disk space")
code("""
import shutil

def free_gb(path="/content" if os.path.isdir("/content") else "/"):
    return shutil.disk_usage(path).free / 1e9

print(f"Free local disk: {free_gb():.1f} GB; archive: {ZIP_BYTES / 1e9:.2f} GB")
# Copy needs ~1x archive size; extraction needs the uncompressed size (checked after reading the zip index).
if not os.path.isfile(f"{EXTRACT_DIR}/.extracted_ok") and free_gb() < ZIP_BYTES / 1e9 + 5:
    raise RuntimeError("Not enough local disk to copy the archive (need archive size + 5 GB headroom).")
""")

md("""
## 4. Get the project code
The code is always re-fetched (it is small), so a code folder left over from an earlier run in this runtime is never reused.
The cell then checks the code version, so an outdated bundle on Drive stops here instead of producing old-format outputs.
""")
code("""
import hashlib, subprocess, sys, zipfile
if os.path.isdir(REPO_DIR):
    shutil.rmtree(REPO_DIR)                            # never reuse stale code
if REPO_URL:
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
elif os.path.isfile(CODE_ZIP_ON_DRIVE):
    data = open(CODE_ZIP_ON_DRIVE, "rb").read()
    print(f"Code bundle: {CODE_ZIP_ON_DRIVE} | {len(data)} bytes | sha256 {hashlib.sha256(data).hexdigest()[:16]}")
    with zipfile.ZipFile(CODE_ZIP_ON_DRIVE) as zf:
        zf.extractall(os.path.dirname(REPO_DIR))
else:
    raise RuntimeError("Set REPO_URL or upload the code zip to " + CODE_ZIP_ON_DRIVE)
version_file = f"{REPO_DIR}/src/version.py"
found = "missing (bundle predates versioning)"
if os.path.isfile(version_file):
    ns = {}
    exec(open(version_file).read(), ns)
    found = ns["PIPELINE_VERSION"]
if found != EXPECTED_CODE_VERSION:
    raise RuntimeError(f"Code version {found} != expected {EXPECTED_CODE_VERSION}. The code on Drive is outdated: "
                       f"replace {CODE_ZIP_ON_DRIVE} with the current dist/pathology-gated-xray.zip and rerun.")
os.chdir(REPO_DIR)
for m in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[m]                                 # drop modules imported from an older copy
sys.path.insert(0, REPO_DIR)
print("Code version", found, "at", REPO_DIR)
""")

md("## 5. Copy the ZIP to local disk")
code("""
import time
if os.path.isfile(LOCAL_ZIP) and os.path.getsize(LOCAL_ZIP) == ZIP_BYTES:
    print("Local copy already present:", LOCAL_ZIP)
elif os.path.isfile(f"{EXTRACT_DIR}/.extracted_ok"):
    print("Archive already extracted; skipping copy.")
else:
    t0, done, chunk = time.time(), 0, 64 * 1024 * 1024
    with open(ZIP_ON_DRIVE, "rb") as src, open(LOCAL_ZIP, "wb") as dst:
        while buf := src.read(chunk):
            dst.write(buf)
            done += len(buf)
            if done // (1 << 30) != (done - len(buf)) // (1 << 30):
                print(f"  copied {done / 1e9:.1f} / {ZIP_BYTES / 1e9:.1f} GB ({done / 1e6 / (time.time() - t0):.0f} MB/s)")
    assert os.path.getsize(LOCAL_ZIP) == ZIP_BYTES, "size mismatch after copy"
    print(f"Copied in {(time.time() - t0) / 60:.1f} min")
""")

md("## 6. Read the archive index, check space, extract locally")
code("""
from collections import Counter
if os.path.isfile(f"{EXTRACT_DIR}/.extracted_ok"):
    print("Already extracted:", EXTRACT_DIR)
else:
    with zipfile.ZipFile(LOCAL_ZIP) as zf:
        infos = zf.infolist()
        bad = zf.testzip() if ZIP_BYTES < 2e9 else None  # full CRC test only for small archives (slow)
        assert bad is None, f"corrupt member: {bad}"
        uncompressed = sum(i.file_size for i in infos)
        exts = Counter(i.filename.rsplit(".", 1)[-1].lower() if "." in i.filename.split("/")[-1] else "(dir/none)" for i in infos)
        tops = Counter(i.filename.split("/")[0] for i in infos)
        print(f"Entries: {len(infos)} | uncompressed {uncompressed / 1e9:.2f} GB | extensions {dict(exts.most_common(8))}")
        print("Top-level entries:", dict(tops.most_common(10)))
        print("Non-image files:", [i.filename for i in infos if not i.is_dir() and not i.filename.lower().endswith((".png", ".jpg", ".jpeg", ".dcm"))][:20])
        need = uncompressed / 1e9 + 2
        print(f"Free disk {free_gb():.1f} GB, need ~{need:.1f} GB for extraction")
        if free_gb() < need:
            raise RuntimeError("Not enough disk to extract. Use a runtime with more disk or free space.")
        t0 = time.time()
        zf.extractall(EXTRACT_DIR)
        print(f"Extracted in {(time.time() - t0) / 60:.1f} min")
    open(f"{EXTRACT_DIR}/.extracted_ok", "w").write("ok")
    if DELETE_LOCAL_ZIP_AFTER_EXTRACT:
        os.remove(LOCAL_ZIP)
        print("Deleted local zip copy (Drive copy untouched).")
print(f"Free disk now: {free_gb():.1f} GB")
""")

md("## 7. Verify CSV files and image directory")
code("""
import pandas as pd
reports_csv = glob.glob(f"{EXTRACT_DIR}/**/indiana_reports.csv", recursive=True)
proj_csv = glob.glob(f"{EXTRACT_DIR}/**/indiana_projections.csv", recursive=True)
if len(reports_csv) != 1 or len(proj_csv) != 1:
    print("All CSV files in the archive:", glob.glob(f"{EXTRACT_DIR}/**/*.csv", recursive=True))
    raise FileNotFoundError("Expected exactly one indiana_reports.csv and one indiana_projections.csv")
DATA_ROOT = os.path.dirname(reports_csv[0])
assert os.path.dirname(proj_csv[0]) == DATA_ROOT, "CSV files are in different folders"
rep = pd.read_csv(reports_csv[0])
proj = pd.read_csv(proj_csv[0])
print("Data root:", DATA_ROOT)
print("reports:", rep.shape, list(rep.columns))
print("projections:", proj.shape, list(proj.columns))
missing_cols = {"uid", "findings", "impression"} - set(rep.columns) | {"uid", "filename", "projection"} - set(proj.columns)
assert not missing_cols, f"missing required columns: {missing_cols}"

# Locate the folder that actually holds the listed image files.
sample = str(proj["filename"].iloc[0])
hits = [os.path.join(r, sample) for r, _, fs in os.walk(EXTRACT_DIR) if sample in fs]
assert hits, f"image {sample} not found anywhere under {EXTRACT_DIR}"
IMAGES_DIR = os.path.relpath(os.path.dirname(hits[0]), DATA_ROOT)
on_disk = set(os.listdir(os.path.join(DATA_ROOT, IMAGES_DIR)))
listed = set(proj["filename"].astype(str))
print(f"Image dir: {IMAGES_DIR} | files on disk: {len(on_disk)} | listed: {len(listed)} | "
      f"listed but missing: {len(listed - on_disk)} | on disk but unlisted: {len(on_disk - listed)}")
if len(hits) > 1:
    print("WARNING: sample image found in several folders:", hits)
""")

md("## 8. Run ONLY stage 00 (dataset inspection)")
code("""
os.environ["PGX_DATA_ROOT"] = DATA_ROOT
os.environ["PGX_IMAGES_DIR"] = IMAGES_DIR
os.environ["PGX_CACHE_DIR"] = f"{DRIVE_ROOT}/cache"
os.environ["PGX_RESULTS_DIR"] = f"{REPO_DIR}/results"
os.environ["PGX_REPORTS_DIR"] = f"{REPO_DIR}/reports"
r = subprocess.run([sys.executable, "experiments/run_all.py", "--config", "configs/default.yaml", "--stages", "00"],
                   capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-3000:])
assert r.returncode == 0, "stage 00 failed"
INSPECTION_MD = f"{REPO_DIR}/reports/dataset_inspection.md"
INSPECTION_JSON = f"{REPO_DIR}/results/dataset_inspection.json"
try:
    from IPython.display import Markdown, display
    display(Markdown(open(INSPECTION_MD).read()))
except ImportError:
    print(open(INSPECTION_MD).read())
""")

md("## 9. Save the inspection report to Google Drive")
code("""
import datetime
out_dir = f"{DRIVE_ROOT}/inspection"
os.makedirs(out_dir, exist_ok=True)
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
for src in (INSPECTION_MD, INSPECTION_JSON):
    base = os.path.basename(src)
    shutil.copy(src, f"{out_dir}/{base}")                       # latest
    shutil.copy(src, f"{out_dir}/{stamp}_{base}")               # timestamped history
print("Saved to", out_dir, sorted(os.listdir(out_dir)))
""")

md("## 10. Automatic problem checks")
code("""
import json
info = json.load(open(INSPECTION_JSON))
problems = []
if info["n_unique_report_uids"] != info["n_report_rows"]: problems.append("duplicate uids in reports CSV")
if info["n_duplicate_filenames"]: problems.append(f"{info['n_duplicate_filenames']} duplicated image filenames")
if info["uids_images_only"]: problems.append(f"{info['uids_images_only']} image uids without a report (dropped by the loader)")
if info["uids_reports_only"]: problems.append(f"{info['uids_reports_only']} reports without any image (dropped by the loader)")
if info.get("n_listed_images_missing_on_disk"): problems.append(f"{info['n_listed_images_missing_on_disk']} listed images missing on disk")
for r in info.get("unlisted_image_files", []):
    problems.append(f"unlisted image {r['filename']} (uid from name {r['uid_from_filename']}, in reports: {r['uid_in_reports_csv']}, "
                    f"identical to listed: {r['byte_identical_to_listed'] or 'none'}) -> {r['decision']}")
ex = info.get("study_exclusions", {})
if ex: problems.append(f"excluded {ex['excluded_empty_findings_and_impression']} empty reports and {ex['excluded_no_listed_image_on_disk']} image-less studies; usable studies: {ex['usable_studies']}")
unexpected = set(info["projection_counts"]) - {"Frontal", "Lateral"}
if unexpected: problems.append(f"unexpected projection values: {unexpected}")
if not info["patient_id_column_present"]: problems.append("no patient-ID column (documented limitation; split by study uid)")
print("\\n".join("PROBLEM/NOTE: " + p for p in problems) or "No problems detected.")
json.dump(problems, open(f"{DRIVE_ROOT}/inspection/problems.json", "w"), indent=1)
""")

md("""
## 11. Data preparation: stages 01, 02, 02b (CPU only)
* Stage 01 (exclusions + label-free split by study uid) and stage 02 (rule-based labels, annotation template) are **skipped**
  when their outputs already exist on Drive and were built from the same CSVs and seed (`FORCE_PREP = True` re-runs them).
  The annotation template is never overwritten once written.
* Stage 02b always runs: it builds `dataset_summary.md` from the stage 00-02 outputs and cross-checks them.
""")
code("""
from src.data.summary import expected_paths, prep_outputs_current
from src.utils.config import load_config

def run_stages(*ids):
    r = subprocess.run([sys.executable, "experiments/run_all.py", "--config", "configs/default.yaml", "--stages", *ids],
                       capture_output=True, text=True)
    print(r.stdout[-4000:], r.stderr[-4000:])
    assert r.returncode == 0, f"stages {ids} failed"

if RUN_PREP:
    cfg = load_config("configs/default.yaml")
    current, reasons = prep_outputs_current(cfg)
    if current and not FORCE_PREP:
        print("Stage 01-02 outputs are current (same CSVs and seed): skipping re-splitting and re-labeling.")
    else:
        print("Running stages 01-02:", "; ".join(reasons) or "FORCE_PREP")
        run_stages("01", "02")
    run_stages("02b")
""")

md("## 12. Verify every expected output, then save to Drive")
code("""
if RUN_PREP:
    P = expected_paths(load_config("configs/default.yaml"))
    rows = [(k, str(v), v.exists()) for k, v in P.items()]
    for k, v, ok in rows:
        print(f"{'OK     ' if ok else 'MISSING'} {k:22s} {v}")
    missing = [k for k, _, ok in rows if not ok]
    if missing:
        raise FileNotFoundError(f"Not copying anything: missing outputs {missing}")
    assert "/sealed/" in str(P["test_labels_sealed"]), "test labels must live in the sealed cache"
    assert str(P["annotation_template"]).startswith(DRIVE_ROOT), "annotation template must be on Drive"

    prep_dir = f"{DRIVE_ROOT}/prep"
    os.makedirs(prep_dir, exist_ok=True)
    to_copy = {"dataset_summary.md": P["summary_md"], "dataset_summary.json": P["summary_json"],
               "dataset_inspection.md": P["inspection_md"], "dataset_inspection.json": P["inspection_json"]}
    for name, src in to_copy.items():
        shutil.copy(src, f"{prep_dir}/{name}")
    shutil.copytree(f"{REPO_DIR}/results", f"{prep_dir}/results", dirs_exist_ok=True)   # aggregate CSV/JSON only
    print("Saved to", prep_dir, sorted(os.listdir(prep_dir)))
    print("Annotation template (Drive only):", P["annotation_template"])
    try:
        display(Markdown(open(P["summary_md"]).read()))
    except NameError:
        print(open(P["summary_md"]).read())
""")

md("""
---
## STOP: experiments are disabled
Review the inspection report and dataset summary above (saved to `MyDrive/pgx/inspection/` and `MyDrive/pgx/prep/`) before enabling anything below.
To continue later, set `RUN_EXPERIMENTS = True` in the settings cell and switch to a **GPU** runtime.
""")
code("""
if not RUN_EXPERIMENTS:
    raise SystemExit("Stopping before embedding extraction (RUN_EXPERIMENTS = False).")
""")

md("## Later: dependencies, splits, labeling, embeddings, tuning, single test run")
code("""
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
def stage(*ids):
    r = subprocess.run([sys.executable, "experiments/run_all.py", "--config", "configs/default.yaml", "--stages", *ids])
    assert r.returncode == 0, f"stages {ids} failed"
subprocess.run([sys.executable, "experiments/s03_extract_embeddings.py", "--config", "configs/default.yaml", "--subset", "32"], check=True)
stage("03")
stage("04", "05", "06")
""")
code("""
stage("07")   # the single test run (refuses to run twice)
stage("08", "09")
shutil.copytree("results", f"{DRIVE_ROOT}/repo_outputs/results", dirs_exist_ok=True)
shutil.copytree("reports", f"{DRIVE_ROOT}/repo_outputs/reports", dirs_exist_ok=True)
shutil.copytree("configs/frozen", f"{DRIVE_ROOT}/repo_outputs/frozen", dirs_exist_ok=True)
""")


def build() -> dict:
    cells = []
    for kind, text in CELLS:
        cell = {"cell_type": kind, "metadata": {}, "source": text.splitlines(True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {"cells": cells, "metadata": {"colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "notebooks" / "colab_pipeline.ipynb"
    out.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    print("wrote", out)
