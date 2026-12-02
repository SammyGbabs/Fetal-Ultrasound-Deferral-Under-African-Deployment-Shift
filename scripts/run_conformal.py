"""Conformal prediction sets: coverage and set size under deployment shift.

For every model variant, its single models (averaged over the 5 seeds) and
its 5-seed ensemble, raw and temperature-scaled, three set methods (lac, aps,
lac_class; see src/eval/conformal.py) and three error targets (alpha 0.05,
0.02 and 0.01; the models are about 99.5% accurate in Spain, so looser targets
say nothing):

  1. Fit qhat on Spanish validation (masked validation for masked test
     conditions), leaked images removed, exactly the rows T6 and T7 use.
  2. Build sets on every test condition the variant has.
  3. Report coverage, set size, the share of single-plane sets (answers),
     errors among answers, coverage per plane, and the usual confidence
     threshold deferral set to answer the same share of Spanish validation
     images ("matched"), so the two can be compared at the same budget.
  4. 95% intervals from 2,000 patient-level resamples, the same resample for
     every method, seed and calibration within a group.

Groups: per country and caliper-free for africa_test, familiar machines and
Voluson S10 for spain_test, as in T7; every other condition is reported whole.
Nothing is fitted or chosen on African images. MC dropout is not used.

Resumable: each variant is saved to eval/conformal/per_variant/ when done and
skipped on rerun (--redo recomputes everything). Writes:
    eval/conformal/conformal_results.csv   one row per variant x predictor x
                                           calib x method x alpha x group x metric
    eval/conformal/conformal_qhat.csv      fitted qhat per run, plane and setting

    !python scripts/run_conformal.py --outputs /content/outputs_local
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import calibration, conformal, deferral, io, scores  # noqa: E402
from src.paths import DRIVE_ROOT  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--outputs", default=str(DRIVE_ROOT / "outputs"))
parser.add_argument("--eval-dir", default=str(DRIVE_ROOT / "eval"))
parser.add_argument("--B", type=int, default=2000, help="bootstrap resamples")
parser.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.02, 0.01])
parser.add_argument("--duplicates", default=str(io.DUPLICATES_FILE))
parser.add_argument("--redo", action="store_true")
args = parser.parse_args()
outputs_root = Path(args.outputs)
out_dir = Path(args.eval_dir) / "conformal"
progress_dir = out_dir / "per_variant"
progress_dir.mkdir(parents=True, exist_ok=True)

CALIBS = ("raw", "ts")
HEADLINE = ("spain_test", "africa_test", "africa_test_q10")
CALIPER_COUNTRIES = {"Ghana", "Uganda"}
N_COLS = len(conformal.PER_IMAGE)


def groups_for(condition: str, split: pd.DataFrame, keep: np.ndarray) -> dict:
    """Same groups as run_t7.py; conditions outside the headline are reported whole."""
    kept = np.zeros(len(split), bool)
    kept[keep] = True
    g = {f"{condition}_all": np.flatnonzero(kept)}
    if condition == "spain_test":
        g["spain_test_familiar"] = np.flatnonzero(kept & split.machine.isin(["Voluson E6", "Aloka"]))
        g["spain_test_s10"] = np.flatnonzero(kept & (split.machine == "Voluson S10"))
    if condition == "africa_test":
        for country in sorted(split.country.unique()):
            g[f"africa_test_{country.lower()}"] = np.flatnonzero(kept & (split.country == country))
        g["africa_test_caliper_free"] = np.flatnonzero(kept & ~split.country.isin(CALIPER_COUNTRIES))
    return g


def logits_only(run_id, condition):
    with np.load(outputs_root / run_id / f"{condition}.npz", allow_pickle=True) as z:
        return z["logits"].astype(np.float64), z["y_true"].astype(int)


def model_outputs(logits_by_run: dict, T: dict, run_ids: list) -> dict:
    """(probs, top plane, uncertainty for the matched threshold deferral) per
    (predictor key, calib). Single models use MSP, the ensemble its entropy,
    as in T7; invalid rows have NaN probabilities and top plane -1."""
    out = {}
    for calib in CALIBS:
        temp = {r: (T[r] if calib == "ts" else 1.0) for r in run_ids}
        per_run = {}
        for r in run_ids:
            p = calibration.probs(logits_by_run[r], temp[r])
            pred, u = scores.msp(logits_by_run[r], temp[r])
            per_run[r] = p
            out[(r, calib)] = (p, pred, u)
        pred, u, _ = scores.ensemble([logits_by_run[r] for r in run_ids],
                                     [temp[r] for r in run_ids])
        out[("ens", calib)] = (np.mean([per_run[r] for r in run_ids], axis=0), pred, u)
    return out


def patient_weights(patients: np.ndarray, B: int, seed: int = 2026) -> np.ndarray:
    """(B, n) row weights: each row counts as often as its patient was drawn."""
    codes, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.empty((B, len(patients)))
    for b in range(B):
        counts = np.bincount(rng.integers(0, len(codes), len(codes)), minlength=len(codes))
        w[b] = counts[inverse]
    return w


manifest = io.load_manifest(outputs_root)
conditions = io.load_conditions().set_index("condition_id")
duplicates = io.load_duplicates(args.duplicates)
rows_and_patients = {f: io.evaluation_rows(f, io.load_split(f), duplicates)
                     for f in conditions["split_file"].unique()}
settings = [(m, a) for m in conformal.METHODS for a in args.alphas]

for variant, vman in manifest.groupby("variant"):
    res_file = progress_dir / f"{variant}_results.csv"
    q_file = progress_dir / f"{variant}_qhat.csv"
    if res_file.exists() and q_file.exists() and not args.redo:
        print(f"skip {variant} (already done)")
        continue
    run_ids = sorted(vman.run_id.unique())
    available = io.conditions_of(manifest, variant)
    tests = [c for c in conditions.index if c in available and not io.is_validation(c)
             and io.validation_condition(c) in available]
    if not tests:
        print(f"skip {variant}: no test condition with its validation condition")
        continue

    # ---- fit on Spanish validation (masked validation for masked conditions) ----
    fitted, q_rows, temps = {}, [], {}
    for vc in sorted({io.validation_condition(c) for c in tests}):
        val_keep = rows_and_patients[conditions.loc[vc, "split_file"]][0]
        val_logits, y_val = {}, None
        for r in run_ids:
            lg, yv = logits_only(r, vc)
            val_logits[r], y_val = lg[val_keep], yv[val_keep]
        T = temps[vc] = {r: calibration.fit_temperature(val_logits[r], y_val) for r in run_ids}
        val_out = model_outputs(val_logits, T, run_ids)
        for (key, calib), (p, _pred, u) in val_out.items():
            for method, alpha in settings:
                qhat = conformal.fit(p, y_val, method, alpha)
                answer_share = float((conformal.predict_sets(p, qhat, method).sum(1) == 1).mean())
                thr = deferral.threshold_for_coverage(u, answer_share)
                fitted[(vc, key, calib, method, alpha)] = (qhat, thr)
                for k in range(conformal.N_CLASSES):
                    q_rows.append({"variant": variant, "run_id": key, "calib": calib,
                                   "method": method, "alpha": alpha, "val_condition": vc,
                                   "plane": k, "qhat": qhat[k],
                                   "val_answer_share": answer_share,
                                   "matched_threshold": thr, "n_cal": len(y_val),
                                   "temperature": T[key] if key in T else np.nan})

    # ---- evaluate every test condition ----
    rows = []
    keys = run_ids + ["ens"]
    combos = [(key, calib, method, alpha) for key in keys for calib in CALIBS
              for method, alpha in settings]
    for condition in tests:
        vc = io.validation_condition(condition)
        split = io.load_split(conditions.loc[condition, "split_file"])
        keep_rows, patients = rows_and_patients[conditions.loc[condition, "split_file"]]
        loaded = {r: logits_only(r, condition) for r in run_ids}
        y = loaded[run_ids[0]][1]
        # temperatures come from the validation condition this test condition uses
        outs = model_outputs({r: loaded[r][0] for r in run_ids}, temps[vc], run_ids)

        F = np.empty((len(y), len(combos) * N_COLS))
        for j, (key, calib, method, alpha) in enumerate(combos):
            p, pred, u = outs[(key, calib)]
            qhat, thr = fitted[(vc, key, calib, method, alpha)]
            sets = conformal.predict_sets(p, qhat, method)
            matched = (u <= thr) & (pred != scores.INVALID_PRED) & (u < scores.INVALID_SCORE)
            F[:, j * N_COLS:(j + 1) * N_COLS] = conformal.per_image(sets, y, pred, matched)

        groups = groups_for(condition, split, keep_rows) if condition in HEADLINE \
            else {f"{condition}_all": keep_rows}
        for group, idx in groups.items():
            Fg = F[idx]
            W = patient_weights(patients[idx], args.B)
            point = conformal.metrics_from_sums(Fg.sum(0).reshape(len(combos), N_COLS))
            boot = np.concatenate([
                conformal.metrics_from_sums((W[i:i + 250] @ Fg).reshape(-1, len(combos), N_COLS))
                for i in range(0, args.B, 250)])                     # (B, combos, metrics)

            for calib in CALIBS:
                for method, alpha in settings:
                    for predictor, members in (("single", run_ids), ("ensemble", ["ens"])):
                        js = [combos.index((k, calib, method, alpha)) for k in members]
                        with warnings.catch_warnings():     # all-NaN: no answers in a resample
                            warnings.simplefilter("ignore", RuntimeWarning)
                            est = np.nanmean(point[js], axis=0)      # seed average
                            draws = np.nanmean(boot[:, js], axis=1)
                        for m, name in enumerate(conformal.METRICS):
                            v = draws[:, m][np.isfinite(draws[:, m])]
                            lo, hi = (np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan))
                            rows.append({"variant": variant, "predictor": predictor,
                                         "calib": calib, "method": method, "alpha": alpha,
                                         "condition": condition, "val_condition": vc,
                                         "group": group, "metric": name, "estimate": est[m],
                                         "ci_low": lo, "ci_high": hi,
                                         "n_seeds": len(run_ids), "n_images": len(idx),
                                         "n_patients": len(np.unique(patients[idx]))})
        print(f"    {variant} {condition} done")

    for df, f in ((pd.DataFrame(rows), res_file), (pd.DataFrame(q_rows), q_file)):
        df.to_csv(f.with_suffix(".tmp"), index=False)
        f.with_suffix(".tmp").rename(f)
    print(f"ok  {variant}: {len(tests)} test conditions, {len(rows)} rows saved")

variants = [v for v in sorted(manifest.variant.unique())
            if (progress_dir / f"{v}_results.csv").exists()]
results = pd.concat([pd.read_csv(progress_dir / f"{v}_results.csv") for v in variants])
qhats = pd.concat([pd.read_csv(progress_dir / f"{v}_qhat.csv") for v in variants])
results.to_csv(out_dir / "conformal_results.csv", index=False)
qhats.to_csv(out_dir / "conformal_qhat.csv", index=False)
print(f"\nWrote {len(results)} rows to {out_dir / 'conformal_results.csv'}")
