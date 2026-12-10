"""Retina study, step 4: JPEG quality 10 copies of EyePACS test and APTOS.

The analogue of the fetal africa_test_q10 condition (docs/retina_protocol.md). Each
preprocessed image is re-encoded once at JPEG quality 10 and the result is stored as
is: decoding that file gives exactly what a receiver would see. Copies sit where
src/data.py looks for them: "data/raw" in the image path replaced by the condition's
image_root from splits/retina/conditions.csv.

    python scripts/retina_compress.py                 # eyepacs_test_q10 and aptos_q10

Existing files are skipped. Run aptos_q10 only after aptos.csv exists (step 3).
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import LOCAL_ROOT, data_path  # noqa: E402

SPLITS = ROOT / "splits" / "retina"


def compress(task: tuple[Path, Path, int]) -> None:
    src, dst, quality = task
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        im.convert("RGB").save(dst.with_suffix(".tmp.jpg"), "JPEG", quality=quality)
    dst.with_suffix(".tmp.jpg").replace(dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--conditions", nargs="+", default=["eyepacs_test_q10", "aptos_q10"])
    args = p.parse_args()
    conditions = pd.read_csv(SPLITS / "conditions.csv", keep_default_na=False).set_index("condition_id")
    for cid in args.conditions:
        c = conditions.loc[cid]
        df = pd.read_csv(SPLITS / c.split_file, keep_default_na=False)
        tasks = [(data_path(r), LOCAL_ROOT / r.replace("data/raw", c.image_root, 1), int(c.quality))
                 for r in df["path"]]
        with ProcessPoolExecutor() as pool:
            list(pool.map(compress, tasks, chunksize=64))
        print(f"{cid}: {len(tasks)} images under {LOCAL_ROOT / c.image_root}")


if __name__ == "__main__":
    main()
