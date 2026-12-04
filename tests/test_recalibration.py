"""Checks for site recalibration. Run:  python -m pytest tests/test_recalibration.py -q"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval import recalibration as R  # noqa: E402

U_MAX = float(np.log(np.log(4)))


def data(n, shift=0.0, err_scale=2.0, seed=0, never_wrong=False):
    """Uncertainty and correctness: errors gather at high uncertainty."""
    r = np.random.default_rng(seed)
    u = np.minimum(r.normal(-4 + shift, 1.2, n), U_MAX - 1e-6)
    correct = np.ones(n, bool) if never_wrong else r.random(n) > 1 / (1 + np.exp(-(u + 0.5) * err_scale))
    return u, correct


def setup(n_site=395, shift=1.0, never_wrong=False, eps=(0.01, 0.02, 0.05)):
    vu, vc = data(541, seed=1)
    su, sc = data(n_site, shift, seed=2, never_wrong=never_wrong)
    spain = R.spain_reference(vu, vc, U_MAX, list(eps), delta=0.05)
    pats = np.repeat(np.arange(n_site // 4 + 1), 4)[:n_site]
    site = R.Site(R.bin_of(su, spain.grid), sc, pats)
    return spain, site, R.patient_orders(pats, 100), (vu, vc)


def test_grid_and_bins():
    vu, _ = data(541)
    grid = R.make_grid(vu, U_MAX)
    assert grid[0] == -np.inf and np.all(np.diff(grid) > 0) and grid[-1] >= U_MAX - 1e-9
    u = np.array([vu.min(), np.median(vu), U_MAX - 1e-9, R.INVALID])
    b = R.bin_of(u, grid)
    assert b[-1] == len(grid)                       # invalid: never answered
    for g in range(len(grid)):                      # answered at g  <=>  u <= grid[g]  <=>  bin <= g
        assert ((b <= g) == (u <= grid[g])).all()


def test_bound_matches_beta_quantile():
    for rate, n, pr, m in [(0.0, 300, 0.0, 0), (0.01, 200, 0.005, 100), (0.05, 40, 0.0, 0)]:
        a = rate * n + pr * m + 0.5
        b = (1 - rate) * n + (1 - pr) * m + 0.5
        ub = beta.ppf(0.95, a, b)
        assert R.bound_below(rate, n, pr, m, 0.05, ub + 1e-6)
        assert not R.bound_below(rate, n, pr, m, 0.05, ub - 1e-6)


def test_patient_orders_keep_patients_together():
    pats = np.repeat(np.arange(30), 3)
    o = R.patient_orders(pats, 20)
    for row in o:
        assert sorted(row) == list(range(90))
        p = pats[row]
        assert all(len(set(p[i:i + 3])) == 1 for i in range(0, 90, 3))
    assert R.patient_orders(pats, 5, length=40).shape == (5, 40)


def test_fixed_and_matching_answer_80_percent_of_spain():
    spain, _, _, (vu, vc) = setup()
    pats = np.arange(541)
    site = R.Site(R.bin_of(vu, spain.grid), vc, pats)
    orders = R.patient_orders(pats, 50)
    for method in ("fixed_80", "match_80"):
        share = R.simulate(site, spain, orders, method, 0.01)["answered"].mean()
        assert abs(share - 0.8) < 0.03, (method, share)


def test_oracle_is_the_loosest_safe_cutoff():
    spain, site, orders, _ = setup()
    for eps in (0.01, 0.05):
        res = R.simulate(site, spain, orders, "oracle", eps)
        a, w = res["answered"][0], res["wrong_answered"][0]
        assert w.sum() <= eps * max(a.sum(), 1)
        g = res["cutoff"][0, 0]
        looser = site.bins <= g + 1                  # one step looser is over eps (or same)
        if looser.sum() > a.sum():
            assert (~site.correct[looser]).sum() > eps * looser.sum()


def test_one_sided_feedback():
    """Online methods see deferred scans and audited answered scans only."""
    spain, site, orders, _ = setup()
    res = R.simulate(site, spain, orders, "online", 0.02, delta=0.5, m=50, rho=0.1)
    a, read, aud, used = res["answered"], res["read"], res["audited"], res["used"]
    assert (read == (~a | aud)).all() and not (aud & ~a).any() and (used == read).all()
    assert 0.05 < aud.sum() / max(a.sum(), 1) < 0.15   # about rho of answered scans
    fixed = R.simulate(site, spain, orders, "fixed_target", 0.02)
    assert not fixed["used"].any() and not fixed["audited"].any()


def test_batch_reads_first_k_then_fixes_cutoff():
    spain, site, orders, _ = setup()
    res = R.simulate(site, spain, orders, "batch", 0.05, k=25, m=0, delta=0.5)
    assert not res["answered"][:, :25].any()
    assert (res["used"].sum(1) == 25).all()
    c = res["cutoff"][:, 25:]
    assert (c == c[:, :1]).all()                     # fixed after the batch


def test_online_learns_to_answer_a_safe_site():
    """No errors at the site: starting from answering nothing (no prior),
    the strict online rule answers most scans by the end of the stream."""
    spain, site, orders, _ = setup(shift=1.0, never_wrong=True)
    for method in ("online", "full_feedback"):
        res = R.simulate(site, spain, orders, method, 0.05, delta=0.05, m=0, rho=0.05)
        m = R.stream_metrics(res, 0.05)
        assert m["answered_share"].mean() < m["answered_last100"].mean()
        assert m["answered_last100"].mean() > 0.8, (method, m["answered_last100"].mean())
    # ACI starts at the error-target cut-off; with no errors it only ever loosens
    c = R.simulate(site, spain, orders, "online_aci", 0.01, gamma=0.05, rho=0.05)["cutoff"]
    assert (np.diff(c, axis=1) >= 0).all() and (c[:, -1] >= c[:, 0]).all()


def test_strict_full_feedback_is_safe_on_a_shifted_site():
    """With every label, the strict rule keeps errors among answered under the
    target on average, and few streams go over it."""
    spain, site, orders, _ = setup(shift=1.5)
    strict = R.stream_metrics(R.simulate(site, spain, orders, "full_feedback", 0.05, delta=0.05, m=0), 0.05)
    assert np.nanmean(strict["error_among_answered"]) <= 0.05
    assert strict["violation"].mean() <= 0.10
    assert strict["answered_share"].mean() > 0.2      # and it does answer


def test_spanish_prior_ignored_beyond_spanish_scores():
    """Above the highest Spanish score the prior has no weight: a strong prior
    alone (no local labels) never certifies a cut-off there."""
    spain, site, orders, _ = setup(shift=2.0)
    res = R.simulate(site, spain, orders, "batch", 0.05, k=1, m=10_000, delta=0.05)
    assert (res["cutoff"][:, 1:] <= spain.idx_max).all()


def test_invalid_rows_never_answered():
    spain, site, orders, _ = setup()
    bins = site.bins.copy()
    bins[:20] = len(spain.grid)                      # past the grid, like NaN outputs
    bad = R.Site(bins, site.correct, site.patients)
    for method in ("oracle", "match_target", "online", "online_aci"):
        res = R.simulate(bad, spain, orders, method, 0.05, m=50, rho=0.1, gamma=0.05, delta=0.5)
        assert not res["answered"][np.isin(orders, np.arange(20))].any(), method


def test_run_recalibration_end_to_end(tmp_path):
    """Tune on Spanish practice sites, freeze, then run Africa; resumes; refuses
    to run Africa without a committed config."""
    fake, ev = tmp_path / "outputs", tmp_path / "eval"
    subprocess.run([sys.executable, ROOT / "scripts/make_fake_outputs.py", fake], check=True)
    run = lambda *a: subprocess.run([sys.executable, ROOT / "scripts/run_recalibration.py",
                                     "--outputs", fake, "--eval-dir", ev, "--streams", "8", *a],
                                    capture_output=True, text=True)
    missing = run("--phase", "africa", "--config", tmp_path / "nope.json")
    assert missing.returncode != 0 and "commit" in (missing.stdout + missing.stderr)

    assert run("--phase", "tune").returncode == 0
    cfg = json.loads((ev / "recalibration" / "recalibration_config.json").read_text())
    for eps in ("0.01", "0.02"):
        methods = {c["method"] for c in cfg[eps]}
        assert methods == {"batch", "online", "full_feedback", "online_aci"}
        assert len([c for c in cfg[eps] if c["method"] == "batch"]) == 8   # 2 rules x 4 batch sizes
    tuning = pd.read_csv(ev / "recalibration" / "tuning.csv")
    assert set(tuning.site) == {"spain_s10", "spain_q20", "spain_q10"}
    assert not tuning.site.str.startswith("africa").any()

    frozen = tmp_path / "frozen.json"
    shutil.copy(ev / "recalibration" / "recalibration_config.json", frozen)
    first = run("--phase", "africa", "--config", frozen)
    assert first.returncode == 0, first.stderr
    again = run("--phase", "africa", "--config", frozen)
    assert "skip fakecnn (already done)" in again.stdout

    r = pd.read_csv(ev / "recalibration" / "results.csv")
    assert {"africa_all", "africa_q10_all", "africa_caliper_free", "africa_ghana"} <= set(r.site)
    assert set(r[r.predictor != "ensemble"].site) == {"africa_all"}
    assert {"fixed_80", "fixed_target", "match_80", "match_target", "oracle",
            "batch", "online", "full_feedback", "online_aci"} <= set(r.method)
    allp = r[(r.site == "africa_all") & (r.predictor == "ensemble")]
    assert (allp.n_images == 395).all() and (allp.n_patients == 110).all()
    gap = allp[(allp.method == "oracle") & (allp.metric == "gap_to_oracle")]["mean"]
    assert np.allclose(gap, 0)
    curves = pd.read_csv(ev / "recalibration" / "curves.csv")
    assert curves.scan.max() <= 395 and set(curves.site) <= {"africa_all", "africa_q10_all"}


def test_aci_recovers_from_answering_nothing():
    """Started at 'answer nothing', ACI still moves: deferred scans just above
    the cut-off update it, so on an error-free site it climbs and answers."""
    spain, site, orders, _ = setup(shift=1.0, never_wrong=True)
    spain.idx_target = {**spain.idx_target, 0.01: 0}
    for gamma in (0.2, 1.0):
        c = R.simulate(site, spain, orders, "online_aci", 0.01, gamma=gamma, rho=0.05)["cutoff"]
        assert (c[:, -1] > 0).all()                       # every stream left 'answer nothing'
        assert (np.diff(c, axis=1) >= 0).all()            # and only climbs on an error-free site
    big = R.simulate(site, spain, orders, "online_aci", 0.01, gamma=1.0, rho=0.05)
    assert R.stream_metrics(big, 0.01)["answered_last100"].mean() > 0.3


def test_aci_does_not_stick_at_zero():
    """Akachi's case: a site with about 5% error and a 1% target. Streams may
    pass through 'answer nothing', but none should stay there for good."""
    vu, vc = data(541, seed=1)
    r = np.random.default_rng(7)
    su = np.minimum(r.normal(-3.5, 1.2, 395), U_MAX - 1e-6)
    sc = r.random(395) > 0.05
    spain = R.spain_reference(vu, vc, U_MAX, [0.01], delta=0.05)
    pats = np.repeat(np.arange(99), 4)[:395]
    site = R.Site(R.bin_of(su, spain.grid), sc, pats)
    orders = R.patient_orders(pats, 200)
    for gamma in (0.02, 0.05):
        c = R.simulate(site, spain, orders, "online_aci", 0.01, gamma=gamma, rho=0.05)["cutoff"]
        hit_zero = (c == 0).any(1)
        stuck = hit_zero & (c[:, -50:] == 0).all(1) & ~(c[:, :-50] == 0).all(1)
        last_zero = np.array([np.flatnonzero(row == 0).max() if (row == 0).any() else -1 for row in c])
        left_zero = hit_zero & (last_zero < c.shape[1] - 1)
        # every stream that hit zero before the last 50 scans has left it at least once since
        assert (left_zero | ~hit_zero | (last_zero >= c.shape[1] - 50)).all(), gamma


def test_prior_capped_at_spanish_counts():
    spain, _, _, _ = setup()
    w = R.prior_weights(spain, 541)
    inside = np.arange(len(spain.grid)) <= spain.idx_max
    assert (w[inside] <= spain.n_answered[inside]).all()
    assert (w[~inside] == 0).all() and w[0] == 0          # 'answer nothing' answers no Spanish image
    assert w[spain.idx_max] == min(541, spain.n_answered[spain.idx_max])


def test_streams_answering_nothing_are_counted():
    spain, site, orders, _ = setup()
    res = R.simulate(site, spain, orders, "online", 0.01, delta=0.05, m=0, rho=0.05)
    m = R.stream_metrics(res, 0.01)
    none = res["answered"].sum(1) == 0
    assert np.array_equal(m["answered_nothing"], none.astype(float))
    assert (m["violation"][none] == 0).all() and np.isnan(m["error_among_answered"][none]).all()
