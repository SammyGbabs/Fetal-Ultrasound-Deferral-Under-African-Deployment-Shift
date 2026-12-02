# Conformal prediction sets

Instead of one plane per image, each model returns a set of planes that
should contain the true plane for at least 1 - alpha of images. A set with one
plane is an answer; a set with two or more is deferred to a clinician. The
guarantee only holds when test images are exchangeable with the calibration
images (Spanish validation), so the question is how far coverage falls, and
how much the sets grow, under the African, compression and scanner shifts.

Code: `src/eval/conformal.py` (sets and metrics), `scripts/run_conformal.py`
(the run), `tests/test_conformal.py`.

## Run (Colab)

After the usual setup cells, `git pull` and the rsync of outputs:

    !python -m pytest tests/test_conformal.py -q
    !python scripts/run_conformal.py --outputs /content/outputs_local

About 10 to 20 minutes for all 25 variants. If the runtime disconnects, rerun
the same command without changes: finished variants are skipped. `--redo`
recomputes everything (only needed if the code changes).

Writes to `eval/conformal/` on Drive, leaving every other result untouched:

- `conformal_results.csv`: one row per variant x predictor (single, averaged
  over seeds, or ensemble) x calib (raw, ts) x method x alpha x group x metric,
  with a 95% interval from 2,000 patient-level resamples.
- `conformal_qhat.csv`: the fitted threshold per run, plane and setting, the
  share of Spanish validation images answered, and the temperature.
- `per_variant/`: progress files for resuming.

## Design

- **Calibration**: Spanish validation, the 541 images left after removing the
  14 leaked ones (the same rows as T6 and T7); masked test conditions use
  masked validation. Temperatures are fitted on the same images. Nothing is
  fitted or chosen on African images.
- **Methods**: `lac` (1 - probability of the plane), `aps` (probability mass
  ranked above, with a fixed-seed random tie-break; without it the sets
  over-cover badly with 4 planes), `lac_class` (one threshold per plane).
- **Every set keeps the model's top plane.** The models are about 99.5%
  accurate in Spain, so plain sets would otherwise reach the target by
  emptying sets of correctly classified images.
- **Targets**: alpha 0.05, 0.02 and 0.01, i.e. the true plane in the set for
  95%, 98% and 99% of images. Looser targets are above the models' Spanish
  error rate and say nothing.
- **Groups**: as T7 (per country, caliper-free, familiar machines, Voluson S10)
  for spain_test, africa_test and africa_test_q10; every other condition whole.
- **Invalid rows** (NaN outputs, e.g. MobileNetV4 FP16) get the full set:
  always deferred, still counted in coverage.
- **MC dropout is not used** (the quantized runs have none).

## Metrics

| Metric | Meaning |
| --- | --- |
| `coverage` | share of images whose set holds the true plane |
| `mean_set_size` | average number of planes in the set |
| `singleton_rate` | share of images answered (set of one plane) |
| `singleton_error` | share of answers that are wrong |
| `errors_passed` | wrong answers over all images the model gets wrong (as T7) |
| `matched_answered`, `matched_error`, `matched_errors_passed` | the usual confidence-threshold deferral, set to answer the same share of Spanish validation images as the sets do, for comparison at the same budget |
| `coverage_class_0` to `_3` | coverage per plane: 0 abdomen, 1 brain, 2 femur, 3 thorax |

Note: Spanish validation has only 60 abdomen images, so `lac_class` at alpha
0.01 cannot set a finite abdomen threshold (it would need 61): abdomen is then
in every set, and that setting answers only images whose top plane is
abdomen. Report it, but read it with that in mind.

## Checks after the run

1. Tests pass.
2. `spain_test_familiar` coverage (the machines seen in calibration) is at or
   near 1 - alpha for every variant whose Spanish accuracy is high (all except
   the broken INT8 runs and frozen DINOv3); a value clearly below would point
   to a bug. `spain_test_s10` is an unseen scanner, so it may fall short.
3. `n_images` is 3014 for spain_test_all and 395 for africa_test_all.
4. `conformal_qhat.csv` has `n_cal` 541 everywhere.
5. Send `conformal_results.csv` before reading anything into the African
   numbers.
