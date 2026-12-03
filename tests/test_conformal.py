"""Checks for the conformal prediction sets. Run:  python -m pytest tests/test_conformal.py -q"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.eval import conformal  # noqa: E402

rng = np.random.default_rng(0)


def exchangeable(n, seed):
    """Probabilities and labels drawn from them: calibration and test alike."""
    r = np.random.default_rng(seed)
    p = softmax(r.normal(0, 2, (n, 4)) + np.array([1.0, 0.5, 0, -0.5]), axis=1)
    y = np.array([r.choice(4, p=row) for row in p])
    return p, y


def test_quantile_finite_sample_correction():
    s = np.arange(1, 10) / 10                    # 9 scores
    assert conformal.conformal_quantile(s, 0.10) == 0.9     # level ceil(10 * 0.9) / 9 = 1
    assert conformal.conformal_quantile(s, 0.30) == 0.7     # level ceil(10 * 0.7) / 9 = 7/9
    assert conformal.conformal_quantile(s[:5], 0.10) == np.inf   # too few scores: full sets
    assert conformal.conformal_quantile(np.array([]), 0.10) == np.inf


def test_coverage_guarantee_on_exchangeable_data():
    """Average coverage over many calibration/test splits is at least 1 - alpha
    and not far above it, for every method; lac_class holds it per plane.
    (The synthetic model is far less accurate than 1 - alpha, so keeping the
    top plane adds little coverage here.)"""
    for alpha in (0.10, 0.05):
        cov = {m: [] for m in conformal.METHODS}
        per_class = []
        for t in range(40):
            p, y = exchangeable(1500, t)
            cal, test = slice(0, 500), slice(500, None)
            for m in conformal.METHODS:
                q = conformal.fit(p[cal], y[cal], m, alpha)
                sets = conformal.predict_sets(p[test], q, m)
                covered = sets[np.arange(1000), y[test]]
                cov[m].append(covered.mean())
                if m == "lac_class":
                    per_class.append([covered[y[test] == k].mean() for k in range(4)])
        for m in conformal.METHODS:
            assert 1 - alpha - 0.01 <= np.mean(cov[m]) <= 1 - alpha + 0.03, (m, alpha, np.mean(cov[m]))
        assert (np.mean(per_class, axis=0) >= 1 - alpha - 0.02).all()


def test_set_shapes():
    p, y = exchangeable(2000, 99)
    for m in conformal.METHODS:
        big = conformal.predict_sets(p, conformal.fit(p, y, m, 0.05), m).sum(1)
        small = conformal.predict_sets(p, conformal.fit(p, y, m, 0.20), m).sum(1)
        assert (big >= small).all()               # lower alpha never gives smaller sets
    for m in conformal.METHODS:                   # never empty: the top plane is kept
        s = conformal.predict_sets(p, conformal.fit(p, y, m, 0.40), m)
        assert s[np.arange(2000), p.argmax(1)].all()
    # aps with qhat 0 keeps exactly the top plane; with qhat 1 every plane
    zero = conformal.predict_sets(p, np.zeros(4), "aps")
    assert (zero.sum(1) == 1).all() and zero[np.arange(2000), p.argmax(1)].all()
    assert conformal.predict_sets(p, np.ones(4), "aps").all()
    # calibration and test images never share u
    assert not np.isclose(conformal._uniform(50, conformal.CAL_STREAM),
                          conformal._uniform(50, conformal.TEST_STREAM)).any()
    # reproducible: the same sets on a second call
    q = conformal.fit(p, y, "aps", 0.10)
    assert (conformal.predict_sets(p, q, "aps") == conformal.predict_sets(p, q, "aps")).all()


def test_invalid_rows_get_full_sets():
    p, y = exchangeable(300, 5)
    p_bad = p.copy()
    p_bad[:3] = np.nan
    s = conformal.scores_true(p_bad, y, "aps")
    assert (s[:3] == 1.0).all() and np.isfinite(s).all()
    for m in conformal.METHODS:
        q = conformal.fit(p, y, m, 0.10)
        sets = conformal.predict_sets(p_bad, q, m)
        assert sets[:3].all()                     # full set: deferred, covered
        assert (sets[3:] == conformal.predict_sets(p, q, m)[3:]).all()   # other rows unchanged


def test_metrics_from_sums():
    p, y = exchangeable(400, 7)
    q = conformal.fit(p, y, "lac", 0.10)
    sets = conformal.predict_sets(p, q, "lac")
    pred = p.argmax(1)
    matched = p.max(1) > 0.8
    F = conformal.per_image(sets, y, pred, matched)
    m = dict(zip(conformal.METRICS, conformal.metrics_from_sums(F.sum(0))))
    single = sets.sum(1) == 1
    assert np.isclose(m["coverage"], sets[np.arange(400), y].mean())
    assert np.isclose(m["mean_set_size"], sets.sum(1).mean())
    assert np.isclose(m["singleton_rate"], single.mean())
    assert np.isclose(m["singleton_error"], (sets[single].argmax(1) != y[single]).mean())
    assert np.isclose(m["matched_answered"], matched.mean())
    assert np.isclose(m["matched_error"], (pred[matched] != y[matched]).mean())
    assert np.isclose(m["coverage_class_2"], sets[y == 2, 2].mean())
    # a weighted sum (one bootstrap resample) equals the metric on repeated rows
    w = rng.integers(0, 3, 400).astype(float)
    rep = np.repeat(np.arange(400), w.astype(int))
    a = conformal.metrics_from_sums(w @ F)
    b = conformal.metrics_from_sums(F[rep].sum(0))
    assert np.allclose(a, b, equal_nan=True)


def test_run_conformal_end_to_end(tmp_path):
    """On the fake outputs: runs, resumes, fits masked conditions on masked
    validation, holds coverage on Spanish test, and loses it in Africa."""
    fake, ev = tmp_path / "outputs", tmp_path / "eval"
    subprocess.run([sys.executable, ROOT / "scripts/make_fake_outputs.py", fake], check=True)
    f = fake / "fakecnn_s4" / "africa_test.npz"          # FP16-like overflow on one seed
    with np.load(f, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d["logits"][:10] = np.nan
    np.savez(f, **d)
    cmd = [sys.executable, ROOT / "scripts/run_conformal.py", "--outputs", fake,
           "--eval-dir", ev, "--B", "20"]
    subprocess.run(cmd, check=True)
    again = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "skip fakecnn (already done)" in again.stdout

    r = pd.read_csv(ev / "conformal" / "conformal_results.csv")
    q = pd.read_csv(ev / "conformal" / "conformal_qhat.csv")
    assert set(r.method) == set(conformal.METHODS) and set(r.alpha) == {0.05, 0.02, 0.01}
    assert (r[r.condition.str.endswith("_masked")].val_condition == "spain_val_masked").all()
    assert (r[~r.condition.str.endswith("_masked")].val_condition == "spain_val").all()
    assert set(q.val_condition) == {"spain_val", "spain_val_masked"}
    key = ["variant", "predictor", "calib", "method", "alpha", "group", "metric"]
    assert not r.duplicated(key).any()
    assert {"africa_test_ghana", "africa_test_caliper_free", "spain_test_s10"} <= set(r.group)

    est = r[(r.metric == "coverage") & (r.calib == "raw")].set_index(
        ["variant", "predictor", "method", "alpha", "group"]).estimate
    for (v, pr, m, a, g), c in est.items():
        if g == "spain_test_all":
            assert c >= 1 - a - 0.02, (v, pr, m, a, c)           # exchangeable: target held
    for v in ("fakecnn", "fakevit"):
        assert est[(v, "ensemble", "lac", 0.05, "africa_test_all")] < \
            est[(v, "ensemble", "lac", 0.05, "spain_test_all")]
    point = r[r.metric.isin(["coverage", "mean_set_size", "singleton_rate"])]
    assert point.estimate.notna().all() and (point.ci_low <= point.estimate + 1e-9).all() \
        and (point.estimate <= point.ci_high + 1e-9).all()
