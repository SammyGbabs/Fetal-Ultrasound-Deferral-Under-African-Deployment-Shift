# Retina study: how to run it

What to run, in order, for the study fixed in `docs/retina_protocol.md`. The fetal
pipeline is unchanged: retina runs are picked out by `task: retina` in their config
(`src/tasks.py`) and write under `DRIVE_ROOT/retina/` (`runs/`, `outputs/`).

## 0. Accounts and data access (everyone who downloads)

- A Kaggle account, with the rules accepted for both competitions:
  `diabetic-retinopathy-detection` (EyePACS, 2015) and `aptos2019-blindness-detection`.
- EyePACS test labels **with the `Usage` column** (Public / Private). Kaggle published them after the
  competition (`retinopathy_solution.csv`). The split script stops if `Usage` is missing.
- Messidor-2 (practice site 3, config B): request it from ADCIS now. The adjudicated grades
  (`messidor_data.csv`: image_id, adjudicated_dr_grade, adjudicated_gradable) are a
  separate public download. If access is not granted by 20 Dec 2026, skip it (protocol).

## 1. Get the images to 384 px (one person, once)

EyePACS is about 88 GB of multi-part archives, so where it is unpacked matters. Use a machine
with enough free disk (a Kaggle notebook with the competition attached, or a Colab
session with the Kaggle API), unpack, then:

    python scripts/retina_preprocess.py --src <eyepacs train folder> --dst data/raw/retina/eyepacs
    python scripts/retina_preprocess.py --src <eyepacs test folder>  --dst data/raw/retina/eyepacs
    python scripts/retina_preprocess.py --src <aptos train_images>   --dst data/raw/retina/aptos
    python scripts/retina_preprocess.py --src <messidor-2 images>    --dst data/raw/retina/messidor2

(`--dst` is relative to `LOCAL_ROOT`, as for the fetal data.) Train and test go in the
same EyePACS folder: names never clash. Check each `preprocess_log.csv` for failures and
for `no_retina_found` (images kept whole); send me the counts.

Then pack `data/raw/retina/` into one tar on the shared Drive (about 5 GB). Each later
session copies it to local disk and unpacks it, as with the fetal images.

## 2. Splits, duplicates, compressed copies (once)

    python scripts/build_retina_splits.py \
        --eyepacs-train-labels trainLabels.csv --eyepacs-test-labels retinopathy_solution.csv \
        --aptos-labels train.csv [--messidor-labels messidor_data.csv]
    python scripts/retina_duplicates.py
    python scripts/retina_compress.py

- The split script checks every count against the protocol and stops on a mismatch.
- **Look at `splits/retina/aptos_near_duplicates.png` before committing.** Fundus photos look
  alike at thumbnail size; if different eyes are matched, tell me before going on.
- Commit `splits/retina/` (CSVs only). Never regenerate it afterwards.
- The q10 copies are written to local disk; rerun `retina_compress.py` in a new session
  (fast) or tar them to Drive.

## 3. Timing run, then training (shared)

    python src/train.py --config configs/retina/rn50_s0.yaml --smoke

Send me `training_minutes` and the GPU from the smoke run; I'll turn it into a per-run estimate.

If a model runs out of GPU memory at batch 64, add `grad_checkpointing: true` to that
model's five configs. It recomputes activations instead of storing them and changes no
result. Record it in `docs/training_decisions.md`. Batch size and learning rate stay as they are.

Suggested split (about equal GPU time):

| Who | Configs |
|---|---|
| David | `convnext_s*`, `vits16_s*` |
| Noel | `dinov3s_s*`, `rn50_s*` |
| Samuel | `effb0_s*`, `mnv4_s*`, `dinov3s_frozen_s*` |

    python src/train.py --config configs/retina/convnext_s*.yaml

Finished runs are skipped on rerun, as in the fetal study.

## 4. Inference on EyePACS and Messidor-2 only

    python src/infer.py --task retina --run all

APTOS conditions are skipped automatically: `src/infer.py` refuses them until
`configs/retina_recalibration_frozen_A.json` and `_B.json` are committed (protocol step 5).

## Still to come (I'll send these while training runs)

- INT8 quantization and the evaluation, conformal and recalibration scripts for `--task retina`.
- The tune phase (configs A and B), then the one APTOS run.
