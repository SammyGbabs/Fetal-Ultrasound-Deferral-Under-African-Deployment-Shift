"""Retina study, step 3: de-duplicate APTOS before any model sees it, and write aptos.csv.

Same detector as the fetal study (scripts/find_duplicates.py: exact pixel hash, then
perceptual hash confirmed by thumbnail correlation >= 0.95). APTOS has no patient IDs,
so every pair of APTOS images is compared. APTOS is also compared with EyePACS train,
so no target image was seen in training. Per group the first copy is kept
(EyePACS train first, then the lowest APTOS image ID); every other copy is dropped.

    python scripts/retina_duplicates.py            # add --skip-eyepacs to compare APTOS only

Writes splits/retina/aptos.csv (the target), splits/retina/aptos_duplicates.csv and,
next to them, aptos_duplicate_pairs.csv and aptos_near_duplicates.png to check by eye.
Look at aptos_near_duplicates.png before committing: fundus photos all look alike at
thumbnail size, so check that the near matches really are the same photo. If the sheet
shows different eyes matched, raise the threshold, rerun, and log the change in
docs/retina_protocol.md. That is allowed only because no model has seen APTOS yet.
Commit the CSVs; the stream length of the retina study is the length of aptos.csv.
"""
import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from find_duplicates import find_duplicates, fingerprint_file, near_sheet  # noqa: E402
from src.paths import data_path  # noqa: E402

OUT = ROOT / "splits" / "retina"
ORDER = ["eyepacs_train", "aptos_all"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--skip-eyepacs", action="store_true", help="do not compare with EyePACS train")
    args = p.parse_args()
    splits = ORDER[1:] if args.skip_eyepacs else ORDER
    df = pd.concat([pd.read_csv(OUT / f"{s}.csv", keep_default_na=False).assign(split=s) for s in splits],
                   ignore_index=True)
    # EyePACS images count as one "patient", so only pairs involving APTOS are compared
    df.loc[df["split"] == "eyepacs_train", "patient_id"] = "EYEPACS"
    with ProcessPoolExecutor() as pool:
        prints = list(pool.map(fingerprint_file, [data_path(x) for x in df["path"]], chunksize=64))
    print(f"fingerprinted {len(df)} images from {', '.join(splits)}")
    exact = [x[0] for x in prints]
    hashes = np.array([x[1] for x in prints], dtype=np.uint64)
    thumbs = np.stack([x[2] for x in prints])
    duplicates, matched = find_duplicates(df, exact, hashes, thumbs, split_order=ORDER)

    # Only APTOS copies are dropped; EyePACS pairs among themselves are not our concern here
    dropped = duplicates[duplicates["split"] == "aptos_all"]
    aptos = pd.read_csv(OUT / "aptos_all.csv", keep_default_na=False)
    clean = aptos[~aptos["image_id"].isin(dropped["image_id"])]
    clean.to_csv(OUT / "aptos.csv", index=False)
    dropped.to_csv(OUT / "aptos_duplicates.csv", index=False)
    involved = set(dropped["image_id"]) | set(dropped["duplicate_of"])
    matched = matched[matched["a"].isin(involved) | matched["b"].isin(involved)]
    matched.to_csv(OUT / "aptos_duplicate_pairs.csv", index=False)
    of_eyepacs = dropped["duplicate_of"].isin(set(df.loc[df.split == "eyepacs_train", "image_id"])).sum()
    print(f"APTOS: {len(aptos)} images, {len(dropped)} dropped as duplicates "
          f"({of_eyepacs} of an EyePACS train image), {len(clean)} kept in aptos.csv "
          f"({clean['label'].mean():.1%} referable)")
    near_sheet(df, matched, OUT / "aptos_near_duplicates.png")


if __name__ == "__main__":
    main()
