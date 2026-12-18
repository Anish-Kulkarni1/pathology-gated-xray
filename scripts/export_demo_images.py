"""Export downsized study images for the RAD-AI app into the private (gitignored) cache.

The dataset images are not stored in the repository (CC BY-NC-ND 4.0 dataset; see README). The app
shows images for demonstration and retrieval cases only if local copies exist in
``<private cache>/images`` (or ``$RADAI_IMAGE_DIR``). This script writes them, reading straight from
the Kaggle archive without extracting it, so it runs in Colab or locally.

Examples
--------
Validation studies only (the demo cases come from here), ~1.1k images:

    python scripts/export_demo_images.py --archive /content/drive/MyDrive/pgx/data/archive.zip \
        --private cache/real --splits val

Also the TRAIN library, so retrieved candidate studies can be shown later:

    python scripts/export_demo_images.py --archive archive.zip --private cache/real --splits val train

Test images are refused: the test split stays sealed.
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

log = logging.getLogger("export_demo_images")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive", type=Path, help="Kaggle archive.zip (read without extracting)")
    src.add_argument("--image-root", type=Path, help="folder that contains the extracted PNGs (searched recursively)")
    ap.add_argument("--private", type=Path, default=Path("cache/real"), help="private cache (has data/ and splits/)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: <private>/images)")
    ap.add_argument("--splits", nargs="+", default=["val"], choices=["val", "train"])
    ap.add_argument("--size", type=int, default=768, help="longest side in pixels")
    ap.add_argument("--quality", type=int, default=88)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    out = a.out or a.private / "images"
    out.mkdir(parents=True, exist_ok=True)
    studies = pd.read_parquet(a.private / "data" / "studies.parquet", columns=["uid", "filenames"]).set_index("uid")
    uids: list[str] = []
    for s in a.splits:
        uids += [u.strip() for u in (a.private / "splits" / f"{s}_uids.txt").read_text().split() if u.strip()]
    wanted = {Path(fn).name for u in uids if u in studies.index for fn in studies.loc[u, "filenames"]}
    log.info("%d studies in %s → %d image files", len(uids), "+".join(a.splits), len(wanted))

    def write(name: str, data: bytes) -> None:
        im = Image.open(io.BytesIO(data)).convert("L")
        im.thumbnail((a.size, a.size))
        im.save(out / (Path(name).stem + ".jpg"), format="JPEG", quality=a.quality)

    done = 0
    if a.archive:
        with zipfile.ZipFile(a.archive) as z:
            members = {Path(n).name: n for n in z.namelist() if Path(n).name in wanted}
            for name, member in members.items():
                if not (out / (Path(name).stem + ".jpg")).is_file():
                    write(name, z.read(member))
                done += 1
                if done % 250 == 0:
                    log.info("%d / %d", done, len(members))
    else:
        for p in a.image_root.rglob("*"):
            if p.name in wanted:
                if not (out / (p.stem + ".jpg")).is_file():
                    write(p.name, p.read_bytes())
                done += 1
    missing = len(wanted) - done
    log.info("wrote/kept %d images in %s%s", done, out, f" · {missing} not found in source" if missing else "")
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
