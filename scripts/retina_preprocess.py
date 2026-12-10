"""Retina study, step 1: crop every fundus photo to the retina and save it at 384 px.

Same processing for every image of every dataset (docs/retina_protocol.md):
find the retina (pixels brighter than a dark threshold), crop to its bounding box,
pad to a square with black, resize to 384 x 384 (Lanczos), save as JPEG quality 95
under the original file stem. No blur filter, no colour normalisation.

    python scripts/retina_preprocess.py --src /kaggle/input/.../train --dst data/raw/retina/eyepacs
    python scripts/retina_preprocess.py --src aptos/train_images --dst data/raw/retina/aptos

Images already in --dst are skipped, so an interrupted run is continued by rerunning.
Writes <dst>/preprocess_log.csv: one row per image with its original size, the crop
box and a flag for images where no retina was found (kept whole, to be looked at).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SIZE = 384
QUALITY = 95
DARK = 15            # 0-255; pixels at or below it in every channel are background
MIN_FRACTION = 0.01  # a row or column counts as retina if over 1% of it is brighter
EXTENSIONS = {".jpeg", ".jpg", ".png", ".tif", ".tiff"}


def retina_box(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    """(left, top, right, bottom) of the retina, or None if the image is all background."""
    bright = rgb.max(axis=2) > DARK
    rows = np.nonzero(bright.mean(axis=1) > MIN_FRACTION)[0]
    cols = np.nonzero(bright.mean(axis=0) > MIN_FRACTION)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def square(image: Image.Image) -> Image.Image:
    """Pad to a square, centred, with black."""
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def process(task: tuple[Path, Path]) -> dict:
    src, dst = task
    row = {"file": src.name, "stem": src.stem}
    if dst.exists():
        return {**row, "ok": True, "skipped": True}
    try:
        with Image.open(src) as im:
            image = im.convert("RGB")
        row["width"], row["height"] = image.size
        box = retina_box(np.asarray(image))
        row["no_retina_found"] = box is None
        if box is not None:
            image = image.crop(box)
            row["box"] = ",".join(map(str, box))
        tmp = dst.with_suffix(".tmp.jpg")       # renamed when complete, so a crash leaves no half file
        square(image).resize((SIZE, SIZE), Image.LANCZOS).save(tmp, "JPEG", quality=QUALITY)
        tmp.replace(dst)
        row["ok"] = True
    except Exception as e:                       # a corrupt file must not stop the batch
        row["ok"], row["error"] = False, repr(e)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--src", required=True, type=Path, help="folder of original images (searched recursively)")
    parser.add_argument("--dst", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    files = sorted(p for p in args.src.rglob("*") if p.suffix.lower() in EXTENSIONS)
    stems = pd.Series([p.stem for p in files])
    if stems.duplicated().any():
        raise SystemExit(f"{stems.duplicated().sum()} file stems occur twice under {args.src}; "
                         "outputs are named by stem, so pass one dataset folder at a time")
    args.dst.mkdir(parents=True, exist_ok=True)
    tasks = [(p, args.dst / f"{p.stem}.jpg") for p in files]
    todo = sum(not d.exists() for _, d in tasks)
    print(f"{len(files)} images in {args.src}, {todo} still to write to {args.dst}")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(process, tasks, chunksize=64))
    new = pd.DataFrame([r for r in rows if not r.get("skipped")])
    log_file = args.dst / "preprocess_log.csv"
    if log_file.exists():                        # keep what earlier runs recorded for skipped files
        prev = pd.read_csv(log_file, dtype={"stem": str})
        new = pd.concat([prev[~prev.stem.isin(new.get("stem", []))], new], ignore_index=True)
    log = new
    log.to_csv(log_file, index=False)
    print(f"done: {int(log.ok.sum())} ok, {int((~log.ok).sum())} failed, "
          f"{int(log.get('no_retina_found', pd.Series(False)).fillna(False).sum())} with no retina found "
          f"(kept whole). Log: {args.dst / 'preprocess_log.csv'}")


if __name__ == "__main__":
    main()
