# Second benchmark: diabetic retinopathy, EyePACS (US) to APTOS (India)

Status: **draft for review**. Once agreed, commit it before any training run. Nothing
here may change after the first APTOS inference, except to record what happened.

## Why this benchmark

The fetal study asks whether a deferral system set up at one site stays safe at another.
To show the answer is not specific to fetal planes, we repeat the same protocol, with the
same models and code, on a second clinical task with a real country shift. Band et al.
(NeurIPS 2021 Datasets & Benchmarks, "RETINA") built an EyePACS to APTOS country-shift
task for referral under uncertainty. They report fixed referral rates and tune on
in-domain data; they do not ask how a new site should reset its cut-off. That is our
question.

## Task

- Binary referable diabetic retinopathy, as in Band et al. and Leibig et al.: grades 2, 3
  and 4 (moderate or worse) = referable (1); grades 0 and 1 = not referable (0).
- "Answer" = the model's binary call is used; "defer" = the image goes to a grader.

## Data

| Role | Data | Size | Unit for streams and bootstrap |
|---|---|---|---|
| Source: training | EyePACS (Kaggle 2015) train | 35,126 images | patient (left and right eye together) |
| Source: validation (cut-offs, checkpoint selection) | EyePACS validation, Band et al. split | 10,906 | patient |
| Practice site 1 (tuning only) | EyePACS test, Band et al. split | 42,670 | patient |
| Practice site 2 (tuning only) | EyePACS test re-encoded as JPEG q10 | 42,670 | patient |
| Practice site 3 (tuning only, if access granted) | Messidor-2 (France), adjudicated grades | 1,748 images, 874 people | patient |
| **Target (run once, after freeze)** | **APTOS 2019 labelled set** | **3,662 before de-duplication** | **image** |

- EyePACS file names carry the patient ID and eye, so both eyes of one person always stay
  together in splits, streams and bootstrap resamples. Kaggle's Public/Private split was
  drawn per image, so where a person's eyes fall on both sides, both go to the left eye's
  side. Validation and practice-site counts therefore differ slightly from Band et al.'s.
- APTOS has no patient IDs, so images are the unit. Both eyes of one person may appear as
  separate images. This is a stated limitation.
- APTOS de-duplication: the same perceptual-hash procedure as the fetal set
  (`scripts/find_duplicates.py`, `docs/duplicates.md`), run before any model sees APTOS.
  The cleaned count is the stream length.
- APTOS is used whole as the target. Unlike Band et al., we do not take a validation share
  from it: nothing is tuned on APTOS.
- Messidor-2 needs an access request (ADCIS). If access is not granted by **20 Dec 2026**,
  tuning uses practice sites 1 and 2 only. This fallback is decided now.
- Licences: EyePACS and APTOS fall under their Kaggle competition rules; Messidor-2 under the
  ADCIS licence. No image is stored in the repo or redistributed. Each person who
  downloads them accepts the rules on their own account.

## Preprocessing

- Applied once, offline, the same for every split: crop to the retina, rescale so the
  retina fills the frame, resize to **384 x 384**, save as JPEG quality 95.
- No Gaussian-blur "Ben Graham" filter: we keep the images close to what a grading tool
  would see, and the same pipeline then applies to every model.
- Why 384 and not 224 like the fetal study: lesions such as microaneurysms are a few pixels
  wide and are lost at 224. Why not 512 or more: compute (about 3 times 384). Decided
  before any run.

## Models

Same backbones and recipe as the fetal study (`configs/*.yaml`, `docs/training_decisions.md`),
FetalCLIP removed (fetal-ultrasound specific):

- Fine-tuned: ConvNeXt-Tiny, DINOv3-S, EfficientNet-B0, MobileNetV4, ResNet-50, ViT-S/16,
  5 seeds each (30 runs). The 6-member set plays the role of the fetal "strong" set.
- Frozen DINOv3-S linear head, 5 seeds (5 runs): the weak model, as in the fetal study.
- Plain INT8 of ConvNeXt, EfficientNet-B0, MobileNetV4 and ViT-S/16 (stress test, as before).
  FP16 is skipped: in the fetal study it matched FP32.
- Recipe unchanged except: 2 output classes, image size 384, early stopping on EyePACS
  validation balanced accuracy. No learning rate or epoch search. Each config runs once
  per seed. If a model does not fit in GPU memory at batch 64, gradient checkpointing is
  switched on for it (same results, more compute); batch size and learning rate never change.

## Evaluation (same code as the fetal study)

1. **Deferral with source cut-offs** (T6/T7): the same scores, cut-offs from EyePACS
   validation (80% answered, and error targets), patient-level bootstrap on EyePACS, image-level
   on APTOS.
2. **Conformal sets**: LAC, APS and per-class LAC, alpha 5%, 2% and 1%, calibrated on
   EyePACS validation.
3. **Site recalibration**: the same methods, metrics and two-phase run:
   - Error targets **eps = 2% and 5%**. Referable-DR models make far more errors than the
     fetal plane models, and a 1% target would answer almost nothing even in domain.
     Fixed now, from the task, not from any result.
   - Streams: 500 random orders. Two lengths, both reported: **395** (as in the fetal study,
     for comparison) and **the full cleaned APTOS set** (tests whether learning methods
     catch up with more scans, as the label-cost result predicts).
   - Tuning grid and selection rule as in `docs/recalibration.md`. Two frozen configs:
     **A (main, same as the fetal study)** tuned on practice sites 1 and 2 only, which,
     like the Spanish practice sites, come from the source; **B (extension)** tuned on
     all three, to test whether a practice site with real shift (Messidor-2) picks
     safer settings. Both are frozen before APTOS and both are reported.
   - The m = 0, 50, 200, 541 sensitivity rows are run and reported again, whatever
     tuning picks.
   - Target conditions, as in the fetal study: APTOS clean, and APTOS re-encoded as
     JPEG q10 (the analogue of `africa_q10_all`).
4. **Checks against the two likeliest objections**, decided now:
   - *Target choice*: for the fixed and matched baselines and the oracle, error among
     answered and answered share are also reported over a full grid of targets
     (1% to 10%), so no conclusion rests on 2% and 5% alone.
   - *Correlated eyes on APTOS*: confidence intervals are also given with a design
     effect of 2 (each person contributing both eyes, the worst case), i.e. as if half as many
     independent images. A conclusion is only stated if it holds under both.
5. **Prevalence**: about 20% of EyePACS images are referable against about 40% of APTOS.
   This is part of the real shift and is reported, not corrected.

## What differs from the fetal study, and why

Everything not listed here is identical: code, scores, metrics, bootstrap, conformal
methods, recalibration methods, decision rules, tuning grid and rule, stream count,
freeze procedure, backbones, seeds and training recipe. Each difference below is forced
by the data or the task, and was decided before any retina result existed.

| Fetal study | Retina | Reason |
|---|---|---|
| 4 planes | 2 classes (refer / not) | the task |
| 224 px | 384 px | small lesions vanish at 224 |
| eps 1%, 2% | eps 2%, 5% | far higher base error in DR grading |
| unit = woman | unit = patient on EyePACS, image on APTOS | APTOS has no patient IDs |
| FetalCLIP included | removed | fetal-ultrasound specific |
| FP16 and INT8 | INT8 only | FP16 matched FP32 in the fetal study |
| unseen scanner (Voluson S10), JPEG q20 | not available | no scanner metadata; q10 kept as the stronger level |
| masking and label-review analyses | not done | fetal-specific (on-screen text, our own labels) |
| one stream length (395) | 395 and full APTOS | the full length tests the label-cost result |
| no shifted practice site | config B adds Messidor-2 | extension; config A keeps the fetal setup |

## Order of work and the freeze

1. Commit this note.
2. Download, preprocess, build splits (EyePACS and Messidor-2), de-duplicate APTOS.
3. Train all runs; export logits for EyePACS splits and Messidor-2 only.
4. Run the tune phase twice (configs A and B); commit `configs/retina_recalibration_frozen_A.json` and `_B.json`.
5. Only then run APTOS inference and every APTOS evaluation, once.
6. Any problem found after step 5 is fixed in the open: logged here with its date, and
   reported in the paper.

## Compute (estimate, to confirm with one timing run)

- About 1.5 to 3 hours per fine-tuned run on a T4 at 384 px with mixed precision, and less than half that
  on an A100. In total about 60 to 100 T4-hours for the 35 runs.
- Kaggle notebooks give the competition data without a download and about 30 free GPU
  hours a week per account. Three accounts over two weeks cover the runs.
