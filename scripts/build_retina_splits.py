"""Retina study, step 2: build the split CSVs and conditions.csv in splits/retina/.

Reads the original label files and checks them against docs/retina_protocol.md:

    eyepacs_train.csv   EyePACS train (Kaggle 2015 trainLabels), 35,126 images
    eyepacs_val.csv     EyePACS test, Usage = Public  (Band et al. validation), about 10,906
    eyepacs_test.csv    EyePACS test, Usage = Private (Band et al. test, practice site), about 42,670
                        (both eyes of a person follow the left eye, so counts move slightly)
    messidor2.csv       Messidor-2, gradable images only (practice site, config B)
    aptos_all.csv       APTOS 2019 labelled set, 3,662, before de-duplication

aptos.csv, the target, is written later by scripts/retina_duplicates.py, after
de-duplication. Every row: image_id, path, label (1 = referable: grade 2-4),
grade (0-4), patient_id, source, country.

    python scripts/build_retina_splits.py \
        --eyepacs-train-labels trainLabels.csv --eyepacs-test-labels retinopathy_solution.csv \
        --aptos-labels train.csv [--messidor-labels messidor_data.csv [--messidor-exams exams.csv]]

Image paths point to the preprocessed copies (scripts/retina_preprocess.py) under
data/raw/retina/<dataset>/<stem>.jpg. Missing files stop the script. Run once,
then commit splits/retina/ to Git; never regenerate it afterwards.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.paths import data_path  # noqa: E402

OUT = ROOT / "splits" / "retina"
EXPECTED = {"eyepacs_train": 35126, "eyepacs_val": 10906, "eyepacs_test": 42670, "aptos_all": 3662}
COLUMNS = ["image_id", "path", "label", "label_name", "grade", "patient_id", "source", "country"]
NAMES = {0: "not referable", 1: "referable"}


def frame(image_ids, grades, patients, dataset, country) -> pd.DataFrame:
    grades = pd.Series(grades, dtype=int).to_numpy()
    df = pd.DataFrame({
        "image_id": list(image_ids),
        "path": [f"data/raw/retina/{dataset}/{i}.jpg" for i in image_ids],
        "label": (grades >= 2).astype(int),           # moderate or worse = referable
        "grade": grades,
        "patient_id": list(patients),
        "source": dataset,
        "country": country,
    })
    df["label_name"] = df["label"].map(NAMES)
    return df[COLUMNS]


def eyepacs(labels: pd.DataFrame) -> pd.DataFrame:
    """Kaggle names are '<patient>_<left|right>'; both eyes share a patient ID."""
    labels = labels.rename(columns=str.strip)
    patient = "EP_" + labels["image"].str.rsplit("_", n=1).str[0]
    return frame(labels["image"], labels["level"], patient, "eyepacs", "United States")


TOLERANCE = {"eyepacs_val": 0.02, "eyepacs_test": 0.02}   # eyes moved between the two


def check_count(name: str, df: pd.DataFrame, strict: bool) -> None:
    want = EXPECTED.get(name)
    if want is not None and abs(len(df) - want) > TOLERANCE.get(name, 0) * want:
        msg = f"{name}: {len(df)} images, protocol expects {want}"
        if strict:
            raise SystemExit(msg + " (use --no-strict only if the difference is understood and logged)")
        print("WARNING " + msg)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--eyepacs-train-labels", required=True, type=Path)
    p.add_argument("--eyepacs-test-labels", required=True, type=Path,
                   help="test labels with a Usage column (Public / Private)")
    p.add_argument("--aptos-labels", required=True, type=Path, help="APTOS train.csv: id_code, diagnosis")
    p.add_argument("--messidor-labels", type=Path,
                   help="adjudicated grades: image_id, adjudicated_dr_grade, adjudicated_gradable")
    p.add_argument("--messidor-exams", type=Path,
                   help="optional: exam_id, image_id, so both eyes of one person stay together")
    p.add_argument("--no-strict", action="store_true")
    args = p.parse_args()
    strict = not args.no_strict

    splits = {"eyepacs_train": eyepacs(pd.read_csv(args.eyepacs_train_labels))}
    test = pd.read_csv(args.eyepacs_test_labels).rename(columns=str.strip)
    if "Usage" not in test.columns:
        raise SystemExit("EyePACS test labels need the Usage column to recover Band et al.'s split")
    # Kaggle drew Public/Private per image, so one person's two eyes can fall on both sides.
    # Both eyes go where the left eye is (decided in docs/retina_protocol.md before any run).
    test["patient"] = test["image"].str.rsplit("_", n=1).str[0]
    left = test[test["image"].str.endswith("_left")].set_index("patient")["Usage"]
    usage = test["patient"].map(left).fillna(test["Usage"])
    moved = int((usage != test["Usage"]).sum())
    print(f"EyePACS test: {moved} images moved so both eyes of a person share a split")
    splits["eyepacs_val"] = eyepacs(test[usage == "Public"])
    splits["eyepacs_test"] = eyepacs(test[usage == "Private"])

    aptos = pd.read_csv(args.aptos_labels)
    # No patient IDs in APTOS: each image is its own unit (a stated limitation)
    splits["aptos_all"] = frame(aptos["id_code"], aptos["diagnosis"], "AP_" + aptos["id_code"],
                                "aptos", "India")

    if args.messidor_labels:
        m = pd.read_csv(args.messidor_labels)
        m = m[m["adjudicated_gradable"] == 1].copy()
        m["stem"] = m["image_id"].str.rsplit(".", n=1).str[0]
        if args.messidor_exams:
            exams = pd.read_csv(args.messidor_exams)
            exams["stem"] = exams["image_id"].str.rsplit(".", n=1).str[0]
            m = m.merge(exams[["stem", "exam_id"]], on="stem", how="left")
            if m["exam_id"].isna().any():
                raise SystemExit(f"{m['exam_id'].isna().sum()} Messidor-2 images have no exam ID")
            patient = "MS_" + m["exam_id"].astype(str)
        else:
            patient = "MS_" + m["stem"]
        splits["messidor2"] = frame(m["stem"], m["adjudicated_dr_grade"], patient, "messidor2", "France")

    # Checks: expected sizes, labels in range, no EyePACS patient in two splits, files present
    for name, df in splits.items():
        check_count(name, df, strict)
        if not df["grade"].between(0, 4).all():
            raise SystemExit(f"{name}: grades outside 0-4")
    seen = {}
    for name in ("eyepacs_train", "eyepacs_val", "eyepacs_test"):
        for pid in set(splits[name]["patient_id"]):
            if pid in seen:
                raise SystemExit(f"patient {pid} in both {seen[pid]} and {name}")
            seen[pid] = name
    missing = [(n, r) for n, df in splits.items() for r in df["path"] if not data_path(r).exists()]
    if missing:
        print("\n".join(f"  {n}: {r}" for n, r in missing[:10]))
        raise SystemExit(f"{len(missing)} images missing; run scripts/retina_preprocess.py first")

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in splits.items():
        df.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:14s} {len(df):6d} images, {df['patient_id'].nunique():6d} units, "
              f"{df['label'].mean():.1%} referable")

    # Conditions for src/infer.py --task retina. APTOS rows point to aptos.csv, which
    # scripts/retina_duplicates.py writes; the q10 copies come from scripts/retina_compress.py.
    rows = [("eyepacs_train", "eyepacs_train.csv", "none", "", ""),
            ("eyepacs_val", "eyepacs_val.csv", "none", "", ""),
            ("eyepacs_test", "eyepacs_test.csv", "none", "", ""),
            ("eyepacs_test_q10", "eyepacs_test.csv", "jpeg", 10, "data/compressed/retina/eyepacs_test_q10"),
            ("aptos", "aptos.csv", "none", "", ""),
            ("aptos_q10", "aptos.csv", "jpeg", 10, "data/compressed/retina/aptos_q10")]
    if "messidor2" in splits:
        rows.insert(4, ("messidor2", "messidor2.csv", "none", "", ""))
    pd.DataFrame(rows, columns=["condition_id", "split_file", "compression", "quality", "image_root"]
                 ).to_csv(OUT / "conditions.csv", index=False)
    print(f"\nWrote {OUT}. Next: scripts/retina_duplicates.py, then commit splits/retina/.")


if __name__ == "__main__":
    main()
