# Site recalibration of the deferral cut-off

The models answer a scan when its uncertainty is at or below a cut-off set in
Spain. In Africa that cut-off is too cautious. This study compares ways of
resetting it at a new site while keeping the error rate among answered scans
under a safety target (1% and 2%), and what each costs in clinician labels.
Design: the "Design Spec: Site Recalibration of Deferral Thresholds" doc.

Code: `src/eval/recalibration.py` (methods, simulator, metrics),
`scripts/run_recalibration.py` (both phases), `tests/test_recalibration.py`.

## Run (Colab): two phases, with a commit in between

After the usual setup cells, `git pull` and the rsync of outputs:

    !python -m pytest tests/test_recalibration.py -q

**1. Tune on Spain** (about 20 to 45 min):

    !python scripts/run_recalibration.py --phase tune --outputs /content/outputs_local

Writes `eval/recalibration/tuning.csv` and
`eval/recalibration/recalibration_config.json`. Uses Spanish practice sites
only (Voluson S10 images; Spanish test at JPEG quality 20 and 10) and the 8
strong full-precision ensembles.

**2. Commit the frozen settings before any African run.** Copy
`recalibration_config.json` to `configs/recalibration_frozen.json` in the
repo, commit and push it (Samuel). The dated commit is the record that
African results did not shape the settings. Do not edit it afterwards.

**3. Run Africa** (about 30 to 60 min; resumes after a disconnect: rerun the
same command):

    !python scripts/run_recalibration.py --phase africa --outputs /content/outputs_local

It refuses to run without `configs/recalibration_frozen.json`. Writes
`eval/recalibration/results.csv` and `curves.csv`; progress per variant in
`eval/recalibration/per_variant/`.

## What is simulated

Patients arrive in a random order (all of a patient's images together), 500
orders per stream (200 for tuning). At each scan the method answers or defers.
A clinician reads every deferred scan, so its label is revealed; an answered
scan's label stays hidden, except for a random audit share rho of answered
scans in the online methods. Hidden labels only score the method afterwards.
No retraining, no new inference: the saved outputs are replayed.

Streams: all 395 clean African images (110 women; the main result), JPEG
quality 10, the caliper-free countries, and each country (75 to 89 images,
indicative only). Ensembles everywhere; single models (5 seeds) on the clean
pooled stream. Full-precision models and plain INT8 (stress test). Practice
streams in Spain are cut to 395 images to match.

## Methods

| Method | Labels | What it does |
| --- | --- | --- |
| `fixed_80` | none | today's rule: the cut-off answering 80% of Spanish validation |
| `fixed_target` | none | the loosest Spanish cut-off whose 95% error bound on Spanish validation is under the target; **the baseline to beat** |
| `match_80`, `match_target` | none | answer the same share of the site's scans seen so far as in Spain (80%, or the `fixed_target` share). Mapping the site's scores onto the Spanish ones and applying the Spanish cut-off gives the same decisions, so this also covers distribution alignment |
| `batch` | first k scans (10, 25, 50, 100) | a clinician reads the first k; the cut-off is set once from them and fixed |
| `online` | deferred scans + audits | after every patient, the loosest cut-off whose error bound is under the target |
| `full_feedback` | every scan | `online` with every scan labelled: what one-sided feedback costs |
| `online_aci` | deferred scans + audits | adaptive conformal inference: after each answered scan, move the cut-off by gamma times (target minus estimated error); deferred scans in the band just above the cut-off (the next 5% of scans seen) update it too, so it can recover after an error instead of getting stuck at 'answer nothing'. At strict targets ACI is lopsided: a correct scan raises the cut-off by gamma x target, an audited error lowers it by about gamma / rho (at 1% and rho 5%, one error undoes about 2,000 correct scans), so slow recovery is expected and is itself a result |
| `oracle` | every scan, in advance | the loosest fixed cut-off with error at most the target; an upper bound |

**Error bound.** At each candidate cut-off: a Beta posterior on the error rate
among answered scans. Local evidence is the weighted error rate of labelled
scans below the cut-off (audits weighted 1 / rho) with its effective sample
size; the prior is the Spanish validation error rate there, worth m
pseudo-scans but never more than the Spanish validation images answered at
that cut-off, and only inside the range of Spanish scores (above it Spain says
nothing, and that is where a new site's errors gather).

**Two decision rules**, both fixed in advance and both reported:

- `delta = 0.05` (strict): the 95% upper bound must be under the target. A 1%
  target needs about 300 error-free labelled scans, more than one African
  stream holds, so without the Spanish prior this rule answers almost nothing
  at 1%. That is a finding about how much local data a guarantee needs.
- `delta = 0.5` (median): the posterior median must be under the target. It
  answers more with no guarantee; the simulation measures what that costs.

**Tuned on Spain only**: m (0, 50, 200, 541), rho (0.02, 0.05, 0.1), gamma
(0.05, 0.2, 1.0). At a 1% target ACI climbs only about 0.1 grid steps per
correct scan at gamma 0.2 and reaches useful cut-offs only near gamma 1, where
one audited error resets it, so the grid goes that high. For each method, rule, target and batch size, the chosen
setting is the one answering the most on the practice sites among those whose
mean error among answered stays under the target on every practice site with
at most 10% of streams over it; ties go to the more cautious setting (smaller
m, so less reliance on Spain; larger rho; smaller gamma). If none
passes, the setting with the lowest worst-site error is kept and marked
`safe_on_practice: false` in the config. Spanish practice sites have few
errors, so tuning mainly checks behaviour; a stated limitation.

**What tuning found, and the m sensitivity rows (frozen 2026-12-06, before any
African run).** On the practice sites the models are about 99.7% accurate and
the oracle answers every scan, so Spain's own error rates hold there by
construction. Every setting passed (worst error 0.24 to 0.34%), the rule
picked the one answering most, and that is nearly always the largest prior
(m = 541), rho 0.1 and gamma 1.0; the 1% and 2% configs barely differ. Such
sites can show whether a method behaves, but not how far to trust Spain under
shift. So `configs/recalibration_frozen.json` holds two kinds of entry:
`role: main` (the tuning rule's choice) and `role: sensitivity_m` (the same
settings for online, full_feedback and batch k = 50 with m = 0, 50, 200 and
541). All are run and reported on Africa: the m curve is a result, not a
choice. results.csv has no role column; match on params.

## Metrics (per stream; mean and 2.5 to 97.5% range over the 500 orders)

| Metric | Meaning |
| --- | --- |
| `answered_share` | share of the stream the model answered |
| `answered_last100` | the same over the last 100 scans: where the method settles |
| `error_among_answered` | wrong answers over answers |
| `errors_passed` | count of wrong answers: the harm done |
| `violation` | share of streams whose error among answered is over the target |
| `answered_nothing` | share of streams that answered no scan at all; they have no error rate and count as no violation, so read `error_among_answered` and `violation` together with this and `answered_share` |
| `labels_used` | labels the method learned from |
| `extra_reads` | scans a clinician read only so the method could learn (audits, the batch) |
| `settle_scan` | scans until the cut-off stays within 5 grid steps of its final value |
| `gap_to_oracle` | oracle answered share minus the method's |

`curves.csv`: mean running answered share and cumulative wrong answers every
10 scans, ensembles on the clean and JPEG quality 10 streams.

## Checks after each phase

After tuning:
1. Tests pass; `tuning.csv` has sites `spain_s10`, `spain_q20`, `spain_q10`
   only.
2. Look at `recalibration_config.json`: note any `safe_on_practice: false`.

After Africa:
1. `n_images` 395 and `n_patients` 110 for `africa_all`.
2. `fixed_80` answered share on `africa_all` (ensembles) is close to the main
   analysis (25 to 44%), and `oracle` has `gap_to_oracle` 0.
3. Send `results.csv` before reading anything into the comparison.
