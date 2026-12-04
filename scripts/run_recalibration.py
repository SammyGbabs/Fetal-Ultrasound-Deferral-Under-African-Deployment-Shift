"""Site recalibration of the deferral cut-off: tuning on Spain, then Africa.

Two phases, run in this order (see docs/recalibration.md):

  --phase tune    Spanish practice sites only (Voluson S10 images, Spanish
                  test at JPEG quality 20 and 10; streams of 395 images, as
                  long as the African stream). Runs every setting of every
                  method on the 8 strong full-precision ensembles and picks
                  one setting per method and safety target. Writes
                  eval/recalibration/tuning.csv and
                  eval/recalibration/recalibration_config.json.
                  Copy that JSON to configs/recalibration_frozen.json and
                  COMMIT IT before running the African phase: the dated commit
                  is the record that African results did not shape it.

  --phase africa  Reads configs/recalibration_frozen.json and runs every
                  method on African streams: all 395 clean images, JPEG
                  quality 10, the caliper-free countries, and each country.
                  Ensembles for every condition; single models (5 seeds) on
                  clean images. Full-precision models and plain INT8 (stress
                  test). 500 patient-level random orders per stream.
                  Resumable per variant. Writes
                  eval/recalibration/results.csv and curves.csv.

Uncertainty: the ensemble's entropy and the single model's MSP, uncalibrated,
as in T7. Spanish validation (leaked images removed) sets the starting
cut-offs and the prior. Nothing is fitted or chosen on African images.

    !python scripts/run_recalibration.py --phase tune --outputs /content/outputs_local
    !python scripts/run_recalibration.py --phase africa --outputs /content/outputs_local
"""
import argparse
import itertools
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval import io, scores  # noqa: E402
from src.eval import recalibration as R  # noqa: E402
from src.paths import DRIVE_ROOT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--phase", choices=["tune", "africa"], required=True)
parser.add_argument("--outputs", default=str(DRIVE_ROOT / "outputs"))
parser.add_argument("--eval-dir", default=str(DRIVE_ROOT / "eval"))
parser.add_argument("--config", default=str(ROOT / "configs" / "recalibration_frozen.json"))
parser.add_argument("--streams", type=int, default=None,
                    help="random orders per stream (default 200 for tune, 500 for africa)")
parser.add_argument("--variants", nargs="*", default=None,
                    help="africa phase: default every full-precision and plain INT8 variant")
parser.add_argument("--duplicates", default=str(io.DUPLICATES_FILE))
parser.add_argument("--redo", action="store_true")
args = parser.parse_args()
outputs_root = Path(args.outputs)
out_dir = Path(args.eval_dir) / "recalibration"
out_dir.mkdir(parents=True, exist_ok=True)

EPS = (0.01, 0.02)
DELTAS = (0.05, 0.5)              # strict bound, posterior median (both reported)
BATCH_K = (10, 25, 50, 100)
PRIOR_M = (0, 50, 200, 541)
RHO = (0.02, 0.05, 0.1)
GAMMA = (0.05, 0.2, 1.0)
WEAK = {"dinov3s_frozen"}         # excluded from tuning (Spanish accuracy far lower)
U_MAX = {"ensemble": float(np.log(np.log(4))), "single": float(np.log(0.75))}
STREAM_LEN = 395                  # African stream length; practice streams are cut to it

manifest = io.load_manifest(outputs_root)
conditions = io.load_conditions().set_index("condition_id")
duplicates = io.load_duplicates(args.duplicates)
rows_and_patients = {f: io.evaluation_rows(f, io.load_split(f), duplicates)
                     for f in conditions["split_file"].unique()}


def logits_only(run_id, condition):
    with np.load(outputs_root / run_id / f"{condition}.npz", allow_pickle=True) as z:
        return z["logits"].astype(np.float64), z["y_true"].astype(int)


def predictions(variant, condition, rows):
    """{'ensemble': (u, correct), 'single_s0': ..., ...} on the given rows."""
    run_ids = sorted(manifest[manifest.variant == variant].run_id.unique())
    loaded = {r: logits_only(r, condition) for r in run_ids}
    y = loaded[run_ids[0]][1][rows]
    pred, u, _ = scores.ensemble([loaded[r][0][rows] for r in run_ids])
    out = {"ensemble": (u, pred == y)}
    for r in run_ids:
        p, u1 = scores.msp(loaded[r][0][rows])
        out[f"single_s{r.rsplit('_s', 1)[1]}"] = (u1, p == y)
    return out


def spain_refs(variant):
    """Spanish reference (grid, prior, fixed cut-offs) per predictor."""
    keep = rows_and_patients[conditions.loc["spain_val", "split_file"]][0]
    refs = {}
    for name, (u, ok) in predictions(variant, "spain_val", keep).items():
        kind = "ensemble" if name == "ensemble" else "single"
        refs[name] = R.spain_reference(u, ok, U_MAX[kind], EPS, delta=0.05)
    return refs


def sites_for(condition, subsets):
    """[(site name, row indices, patients)] for a condition and named row subsets."""
    split_file = conditions.loc[condition, "split_file"]
    keep, patients = rows_and_patients[split_file]
    split = io.load_split(split_file)
    kept = np.zeros(len(split), bool)
    kept[keep] = True
    out = []
    for name, mask in subsets(split).items():
        idx = np.flatnonzero(kept & mask)
        if len(idx):
            out.append((name, idx, patients[idx]))
    return out


def method_runs(eps, cfg=None):
    """(method, params) to run. Without cfg: the tuning grid; with cfg: the
    frozen settings plus the parameter-free methods."""
    fixed = [("fixed_80", {}), ("fixed_target", {}), ("match_80", {}),
             ("match_target", {}), ("oracle", {})]
    if cfg is None:
        grid = []
        for d, m, k in itertools.product(DELTAS, PRIOR_M, BATCH_K):
            grid.append(("batch", dict(delta=d, m=m, k=k)))
        for d, m, rho in itertools.product(DELTAS, PRIOR_M, RHO):
            grid.append(("online", dict(delta=d, m=m, rho=rho)))
        for d, m in itertools.product(DELTAS, PRIOR_M):
            grid.append(("full_feedback", dict(delta=d, m=m)))
        for g, rho in itertools.product(GAMMA, RHO):
            grid.append(("online_aci", dict(gamma=g, rho=rho)))
        return fixed + grid                         # fixed ones for reference only
    return fixed + [(c["method"], c["params"]) for c in cfg[str(eps)]]


def summarise(res, eps, oracle_share):
    met = R.stream_metrics(res, eps, oracle_share)
    out = {}
    for name in R.STREAM_METRICS:
        v = met[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[name] = (np.nanmean(v), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
    return out


def run_site(ref, u, ok, patients, eps, runs, S, curves=False):
    site = R.Site(R.bin_of(u, ref.grid), ok, patients)
    orders = R.patient_orders(patients, S, STREAM_LEN)
    oracle_share = R.simulate(site, ref, orders, "oracle", eps)["answered"].mean(1)
    rows, curve_rows = [], []
    for method, params in runs:
        res = R.simulate(site, ref, orders, method, eps, **params)
        rows.append((method, params, summarise(res, eps, oracle_share)))
        if curves:
            pos = np.arange(9, orders.shape[1], 10)
            ca = np.cumsum(res["answered"], 1)[:, pos] / (pos + 1)
            ce = np.cumsum(res["wrong_answered"], 1)[:, pos]
            for i, p in enumerate(pos):
                curve_rows.append({"method": method, "params": json.dumps(params, sort_keys=True),
                                   "scan": int(p + 1), "answered_share": ca[:, i].mean(),
                                   "errors_passed": ce[:, i].mean()})
    return rows, curve_rows


def flatten(base, rows):
    out = []
    for method, params, summ in rows:
        for metric, (mean, lo, hi) in summ.items():
            out.append({**base, "method": method, "delta": params.get("delta", np.nan),
                        "k": params.get("k", np.nan), "m": params.get("m", np.nan),
                        "rho": params.get("rho", np.nan), "gamma": params.get("gamma", np.nan),
                        "params": json.dumps(params, sort_keys=True), "metric": metric,
                        "mean": mean, "p2_5": lo, "p97_5": hi})
    return out


# =============================== phase: tune ===============================
if args.phase == "tune":
    S = args.streams or 200
    variants = [v for v in sorted(manifest.variant.unique()) if "-" not in v and v not in WEAK]
    practice = {"spain_s10": ("spain_test", lambda s: (s.machine == "Voluson S10").to_numpy()),
                "spain_q20": ("spain_test_q20", lambda s: np.ones(len(s), bool)),
                "spain_q10": ("spain_test_q10", lambda s: np.ones(len(s), bool))}
    rows = []
    t0 = time.time()
    for variant in variants:
        refs = spain_refs(variant)
        for site_name, (condition, mask) in practice.items():
            if condition not in io.conditions_of(manifest, variant):
                continue
            for _, idx, pats in sites_for(condition, lambda s: {site_name: mask(s)}):
                u, ok = predictions(variant, condition, idx)["ensemble"]
                for eps in EPS:
                    res, _ = run_site(refs["ensemble"], u, ok, pats, eps, method_runs(eps), S)
                    rows += flatten({"variant": variant, "site": site_name, "eps": eps,
                                     "n_images": min(len(idx), STREAM_LEN)}, res)
        print(f"    {variant} tuned ({time.time() - t0:.0f}s)")
    tuning = pd.DataFrame(rows)
    tuning.to_csv(out_dir / "tuning.csv", index=False)

    # pick one setting per (eps, method, delta[, k]): on every practice site,
    # mean error among answered <= eps and at most 10% of streams over eps
    # (averaged over the 8 models); among those, the largest answered share;
    # ties go to the more cautious setting: smaller m (leans less on Spain),
    # larger rho (audits more), smaller gamma (moves more slowly)
    wide = tuning.pivot_table(index=["eps", "method", "params", "site"], columns="metric",
                              values="mean").reset_index()
    by = wide.groupby(["eps", "method", "params"])
    agg = by.agg(answered=("answered_share", "mean"),
                 worst_error=("error_among_answered", "max"),
                 worst_violation=("violation", "max")).reset_index()
    agg = agg[agg.method.isin(["batch", "online", "full_feedback", "online_aci"])].copy()
    agg["p"] = agg.params.map(json.loads)
    agg["safe"] = (agg.worst_error <= agg.eps) & (agg.worst_violation <= 0.10)
    agg["caution"] = agg.p.map(lambda p: (-p.get("m", 0), p.get("rho", 0), -p.get("gamma", 0)))
    config = {}
    for eps in EPS:
        chosen = []
        a = agg[agg.eps == eps]
        groups = a.groupby(a.apply(lambda r: (r.method, r.p.get("delta"), r.p.get("k")), axis=1))
        for (method, delta, k), g in groups:
            pool = g[g.safe] if g.safe.any() else g.nsmallest(1, "worst_error")
            best = pool.sort_values(["answered", "caution"], ascending=[False, False]).iloc[0]
            chosen.append({"method": method, "params": best.p, "safe_on_practice": bool(best.safe),
                           "practice_answered": round(float(best.answered), 4),
                           "practice_worst_error": round(float(best.worst_error), 4)})
        config[str(eps)] = chosen
    config["_note"] = ("Chosen on Spanish practice sites only (Voluson S10, spain_test q20, q10), "
                       "8 strong full-precision ensembles. Commit as configs/recalibration_frozen.json "
                       "before any African run.")
    (out_dir / "recalibration_config.json").write_text(json.dumps(config, indent=2))
    print(f"\nWrote {len(tuning)} rows to tuning.csv and recalibration_config.json "
          f"({sum(len(v) for k, v in config.items() if k != '_note')} settings)")

# =============================== phase: africa ==============================
else:
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        sys.exit(f"{cfg_path} not found: run --phase tune, then commit its "
                 "recalibration_config.json as configs/recalibration_frozen.json")
    cfg = json.loads(cfg_path.read_text())
    S = args.streams or 500
    progress = out_dir / "per_variant"
    progress.mkdir(exist_ok=True)
    variants = args.variants or [v for v in sorted(manifest.variant.unique())
                                 if "-" not in v or v.endswith("-int8")]

    def africa_subsets(s):
        d = {"africa_all": np.ones(len(s), bool),
             "africa_caliper_free": (~s.country.isin(["Ghana", "Uganda"])).to_numpy()}
        for c in sorted(s.country.unique()):
            d[f"africa_{c.lower()}"] = (s.country == c).to_numpy()
        return d

    for variant in variants:
        res_file, cur_file = progress / f"{variant}_results.csv", progress / f"{variant}_curves.csv"
        if res_file.exists() and cur_file.exists() and not args.redo:
            print(f"skip {variant} (already done)")
            continue
        refs = spain_refs(variant)
        rows, curves = [], []
        for condition in ("africa_test", "africa_test_q10"):
            if condition not in io.conditions_of(manifest, variant):
                continue
            subsets = africa_subsets if condition == "africa_test" else \
                (lambda s: {"africa_q10_all": np.ones(len(s), bool)})
            for site_name, idx, pats in sites_for(condition, subsets):
                preds = predictions(variant, condition, idx)
                for name, (u, ok) in preds.items():
                    if name != "ensemble" and site_name != "africa_all":
                        continue                       # single models: clean pooled stream only
                    for eps in EPS:
                        want_curves = name == "ensemble" and site_name in ("africa_all", "africa_q10_all")
                        r, c = run_site(refs[name], u, ok, pats, eps, method_runs(eps, cfg), S,
                                        curves=want_curves)
                        base = {"variant": variant, "predictor": name, "condition": condition,
                                "site": site_name, "eps": eps, "n_images": len(idx),
                                "n_patients": len(np.unique(pats)), "n_streams": S}
                        rows += flatten(base, r)
                        curves += [{**{k: base[k] for k in ("variant", "site", "eps")}, **x} for x in c]
            print(f"    {variant} {condition} done")
        for df, f in ((pd.DataFrame(rows), res_file), (pd.DataFrame(curves), cur_file)):
            df.to_csv(f.with_suffix(".tmp"), index=False)
            f.with_suffix(".tmp").rename(f)
        print(f"ok  {variant}: {len(rows)} rows saved")

    done = [v for v in variants if (progress / f"{v}_results.csv").exists()]
    results = pd.concat([pd.read_csv(progress / f"{v}_results.csv") for v in done])
    curves = pd.concat([pd.read_csv(progress / f"{v}_curves.csv") for v in done])
    results.to_csv(out_dir / "results.csv", index=False)
    curves.to_csv(out_dir / "curves.csv", index=False)
    print(f"\nWrote {len(results)} rows to {out_dir / 'results.csv'}")
