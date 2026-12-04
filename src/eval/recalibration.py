"""Site recalibration of the deferral cut-off: methods and stream simulator.

A deployed model answers a scan when its uncertainty u is at or below a
cut-off t, and defers it to a clinician otherwise. The cut-off was set on
Spanish validation images; at a new site it is usually far too cautious.
These methods reset it at the new site while keeping the error rate among
answered scans under a safety target eps (e.g. 1%).

Scans arrive one patient at a time (all of a patient's images together). A
deferred scan's true label is revealed (a clinician reads it); an answered
scan's label stays hidden from the method, except for a small random share
that is audited (exploration). Hidden labels are used only to score the
method afterwards.

The cut-off is always one of a fixed grid of thresholds: the Spanish
validation uncertainty quantiles, extended up to the largest possible score,
with -inf (answer nothing) as index 0. Every image falls in one bin of that
grid, so a method's whole state is a few per-bin sums, and 500 streams run
in parallel as arrays.

Methods (see docs/recalibration.md):
  fixed_80       today's rule: answer 80% of Spanish validation scans
  fixed_target   the loosest Spanish cut-off whose error-rate bound on
                 Spanish validation stays under eps (no African labels)
  match_80       answer 80% of the scans seen so far at the site (label-free
                 coverage matching; quantile-mapping the site's scores onto
                 the Spanish ones and applying the Spanish cut-off gives the
                 same decisions, since the mapping keeps the order)
  match_target   the same, at the Spanish answered share of fixed_target
  batch          the first k scans are all read by a clinician; the cut-off
                 is then set once from them (plus the Spanish prior), fixed
  online         after every patient, the loosest cut-off whose error-rate
                 bound stays under eps, from all labels so far; answered scans
                 are audited with probability rho, and weighted by 1 / rho
  full_feedback  online with every scan labelled (rho = 1): what the
                 one-sided feedback costs
  online_aci     adaptive conformal inference on the cut-off: after every
                 answered scan, move it by gamma * (eps - estimated error);
                 deferred scans in the band just above the cut-off (the next
                 ACI_BAND share of the scans seen so far; their labels are
                 read anyway) update it the same way, as the scans it would
                 answer next. Without them, one audited error could push the
                 cut-off to 'answer nothing', after which no scan is answered
                 and it never moves again. Even so, ACI is lopsided at strict
                 targets: a correct scan raises the cut-off by gamma * eps, an
                 audited error lowers it by about gamma / rho, so at eps 1%
                 and rho 5% one error undoes ~2,000 correct scans
  oracle         the loosest fixed cut-off whose error rate among answered,
                 with every label known, is at most eps (an upper bound)

Decision rule for batch, online and full_feedback (delta):
  delta = 0.05   strict: the 95% upper bound must be under eps. With a 1%
                 target this needs about 300 error-free labelled scans, more
                 than one African stream holds, so without the Spanish prior
                 these methods answer nothing; that is a finding, not a bug.
  delta = 0.5    median: the posterior median must be under eps, a shrunk
                 point estimate. Answers more, with no guarantee; the
                 simulation measures what that costs in errors.
Both are fixed in advance; neither is tuned.

The error-rate bound: a Beta posterior on the error rate among answered at a
candidate cut-off. Local evidence is the weighted (Hajek) error rate of the
labelled scans below the cut-off with its effective sample size; the prior is
the Spanish validation error rate there, worth m pseudo-scans but never
more than the Spanish validation images actually answered at that cut-off,
and only for cut-offs inside the range of Spanish validation scores: above the highest
Spanish score, Spain says nothing about errors (and that is where a new
site's errors gather), so the prior weight there is 0. The bound is the
posterior's 1 - delta quantile. With m large the method trusts Spain;
with m = 0 it trusts only the site.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import betainc

INVALID = np.finfo(np.float64).max     # same sentinel as scores.INVALID_SCORE
ACI_BAND = 0.05                        # share of seen scans just above the cut-off that also update ACI


# ---- grid of candidate cut-offs ---------------------------------------------

def make_grid(val_u: np.ndarray, u_max: float, n_quantiles: int = 100,
              n_extension: int = 40) -> np.ndarray:
    """Index 0 = -inf (answer nothing); then Spanish validation quantiles at
    1%, 2%, ..., 100%; then n_extension steps up to u_max, the largest score
    the uncertainty measure can take (so every valid scan can be answered)."""
    v = np.asarray(val_u, dtype=np.float64)
    v = v[v < INVALID]
    q = np.quantile(v, np.arange(1, n_quantiles + 1) / n_quantiles)
    top = max(q[-1], u_max)
    ext = np.linspace(q[-1], top, n_extension + 1)[1:]
    return np.unique(np.concatenate([[-np.inf], q, ext]))


def bin_of(u: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Smallest grid index g with u <= grid[g]: the scan is answered at
    cut-off index g' exactly when bin <= g'. Invalid scans (u = INVALID) land
    past the grid and are never answered."""
    return np.searchsorted(grid, np.asarray(u, dtype=np.float64), side="left")


# ---- error-rate bound ---------------------------------------------------------

def bound_below(rate, n_eff, prior_rate, m, delta, eps):
    """True where the 1 - delta upper bound on the error rate is <= eps, i.e.
    where P(error rate <= eps) >= 1 - delta under Beta(a, b) with
    a = rate * n_eff + prior_rate * m + 0.5,
    b = (1 - rate) * n_eff + (1 - prior_rate) * m + 0.5 (Jeffreys prior).
    Uses the Beta CDF at eps, which is much faster than the quantile."""
    rate = np.nan_to_num(rate)
    a = rate * n_eff + prior_rate * m + 0.5
    b = (1 - rate) * n_eff + (1 - prior_rate) * m + 0.5
    return betainc(a, b, eps) >= 1 - delta


def loosest_safe(rate, n_eff, prior_rate, m, delta, eps, n_answered):
    """Largest grid index whose bound is <= eps (0 = answer nothing).
    Candidates where nothing would be answered do not count."""
    ok = bound_below(rate, n_eff, prior_rate, m, delta, eps) & (n_answered > 0)
    ok[..., 0] = True
    idx = np.arange(ok.shape[-1])
    return np.max(np.where(ok, idx, 0), axis=-1)


@dataclass
class Spain:
    """What the site starts from: the grid, and Spanish validation error
    rates and counts at every cut-off."""
    grid: np.ndarray
    prior_rate: np.ndarray       # (G,) error rate among Spanish val answered at each cut-off
    n_answered: np.ndarray       # (G,) Spanish val images answered at each cut-off
    idx_80: int                  # cut-off answering 80% of Spanish val
    share_80: float
    idx_target: dict             # eps -> cut-off index of fixed_target
    share_target: dict           # eps -> Spanish val answered share at that cut-off
    idx_max: int                 # last cut-off inside the Spanish val score range


def spain_reference(val_u, val_correct, u_max, eps_list, delta) -> Spain:
    grid = make_grid(val_u, u_max)
    b = bin_of(val_u, grid)
    G = len(grid)
    n = np.cumsum(np.bincount(b, minlength=G + 1)[:G])
    e = np.cumsum(np.bincount(b, weights=~val_correct, minlength=G + 1)[:G])
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n > 0, e / np.maximum(n, 1), 0.0)
    N = len(val_u)
    # 80% rule as in the main analysis: the 80% quantile of Spanish val u
    idx_80 = int(np.searchsorted(grid, np.quantile(val_u[val_u < INVALID], 0.8), side="left"))
    idx_t, share_t = {}, {}
    for eps in eps_list:
        g = int(loosest_safe(rate, n.astype(float), 0.0, 0.0, delta, eps, n))
        idx_t[eps], share_t[eps] = g, float(n[g] / N)
    idx_max = int(np.searchsorted(grid, np.max(val_u[val_u < INVALID]), side="left"))
    return Spain(grid, rate, n, idx_80, float(n[idx_80] / N), idx_t, share_t, idx_max)


def prior_weights(spain: "Spain", m: float) -> np.ndarray:
    """Prior pseudo-scans at each cut-off: m, but at most the Spanish
    validation images answered there, and 0 above the Spanish score range."""
    G = len(spain.grid)
    w = np.minimum(float(m), spain.n_answered.astype(float))
    return np.where(np.arange(G) <= spain.idx_max, w, 0.0)


# ---- streams --------------------------------------------------------------------

def patient_orders(patients: np.ndarray, n_streams: int, length: int | None = None,
                   seed: int = 2026) -> np.ndarray:
    """(n_streams, L) image indices: patients in a random order, each patient's
    images together (in a random order within the patient). Truncated to
    `length` images if given (practice sites are longer than Africa)."""
    rng = np.random.default_rng(seed)
    codes, inverse = np.unique(patients, return_inverse=True)
    members = [np.flatnonzero(inverse == c) for c in range(len(codes))]
    L = len(patients) if length is None else min(length, len(patients))
    out = np.empty((n_streams, L), dtype=int)
    for s in range(n_streams):
        seq = np.concatenate([rng.permutation(members[c]) for c in rng.permutation(len(codes))])
        out[s] = seq[:L]
    return out


def last_of_patient(orders: np.ndarray, patients: np.ndarray) -> np.ndarray:
    """(S, L) True where the scan is the last of its patient in that stream
    (the cut-off is updated only then: one patient is one visit)."""
    p = patients[orders]
    last = np.ones_like(orders, dtype=bool)
    last[:, :-1] = p[:, 1:] != p[:, :-1]
    return last


# ---- simulation ---------------------------------------------------------------

@dataclass
class Site:
    """One stream source: per-image bin on the grid, correctness, patients."""
    bins: np.ndarray
    correct: np.ndarray
    patients: np.ndarray


def _oracle_index(site: Site, G: int, eps: float) -> int:
    n = np.cumsum(np.bincount(site.bins, minlength=G + 1)[:G])
    e = np.cumsum(np.bincount(site.bins, weights=~site.correct, minlength=G + 1)[:G])
    ok = (n > 0) & (e <= eps * n)
    ok[0] = True
    return int(np.max(np.flatnonzero(ok)))


def simulate(site: Site, spain: Spain, orders: np.ndarray, method: str, eps: float,
             delta: float = 0.05, m: float = 0.0, rho: float = 0.05,
             gamma: float = 0.02, k: int = 50, seed: int = 0) -> dict:
    """Run one method on every stream at once. Returns (S, L) arrays:
    answered, wrong_answered, read (a clinician read the scan: every deferred
    scan, plus audits), used (the method learned from the label), audited
    (read only so the method could learn), and cutoff (grid index in force).
    gamma for online_aci is in grid steps per unit of error signal, scaled by
    the grid length, so one wrong audited answer moves the cut-off down by
    about gamma / rho of the grid."""
    S, L = orders.shape
    G = len(spain.grid)
    rng = np.random.default_rng(seed)
    b = site.bins[orders]                                  # (S, L)
    wrong = ~site.correct[orders]
    last = last_of_patient(orders, site.patients)
    rows = np.arange(S)

    answered = np.zeros((S, L), bool)
    read = np.zeros((S, L), bool)
    used = np.zeros((S, L), bool)
    audited = np.zeros((S, L), bool)
    cutoff = np.zeros((S, L), int)
    learns = method in ("online", "full_feedback", "online_aci")

    # per-bin running sums (bins 0..G; bin G = past the grid / invalid)
    seen = np.zeros((S, G + 1))
    lw = np.zeros((S, G + 1))       # sum of weights of labelled scans
    lw2 = np.zeros((S, G + 1))      # sum of squared weights
    ew = np.zeros((S, G + 1))       # weighted errors

    def bound_choice(prior_m, sel):
        """New cut-off index for the streams in sel (a boolean mask)."""
        cs = lambda x: np.cumsum(x[sel], axis=1)[:, :G]
        W, W2, E = cs(lw), cs(lw2), cs(ew)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(W > 0, E / np.where(W > 0, W, 1), 0.0)
            n_eff = np.where(W2 > 0, W ** 2 / np.where(W2 > 0, W2, 1), 0.0)
        m_vec = prior_weights(spain, prior_m)[None, :]
        n_ans = cs(seen) + np.where(m_vec > 0, spain.n_answered[None, :], 0)
        return loosest_safe(rate, n_eff, spain.prior_rate[None, :], m_vec, delta, eps, n_ans)

    if method == "fixed_80":
        g = np.full(S, spain.idx_80)
    elif method == "fixed_target":
        g = np.full(S, spain.idx_target[eps])
    elif method == "oracle":
        g = np.full(S, _oracle_index(site, G, eps))
    elif method in ("match_80", "match_target"):
        share = spain.share_80 if method == "match_80" else spain.share_target[eps]
        g = np.full(S, spain.idx_80 if method == "match_80" else spain.idx_target[eps])
    elif method in ("online", "full_feedback"):
        g = np.full(S, spain.idx_target[eps]) if m > 0 else np.zeros(S, int)
        if method == "full_feedback":
            rho = 1.0
    elif method == "batch":
        g = np.zeros(S, int)                               # clinician reads the batch
    elif method == "online_aci":
        lam = np.full(S, float(spain.idx_target[eps]))
        g = lam.astype(int)
    else:
        raise ValueError(method)

    for j in range(L):
        bj = b[:, j]
        cutoff[:, j] = g
        ans = bj <= g
        if method == "batch" and j < k:
            ans[:] = False
        answered[:, j] = ans
        # a clinician reads every deferred scan; online methods also audit a
        # random share rho of answered scans, weighted 1 / rho
        if learns:
            audit = ans & (rng.random(S) < rho)
            lab = ~ans | audit
            w = np.where(ans, 1.0 / rho, 1.0)
        else:
            audit = np.zeros(S, bool)
            lab, w = ~ans, np.ones(S)
        read[:, j] = lab
        audited[:, j] = audit
        used[:, j] = lab if learns else (method == "batch" and j < k)
        seen[rows, bj] += 1
        lw[rows, bj] += np.where(lab, w, 0.0)
        lw2[rows, bj] += np.where(lab, w * w, 0.0)
        ew[rows, bj] += np.where(lab & wrong[:, j], w, 0.0)

        # ---- update the cut-off ----
        if method in ("match_80", "match_target"):
            upd = last[:, j]
            if upd.any():
                cum = np.cumsum(seen[upd][:, :G], axis=1)
                target = share * (j + 1)
                g[upd] = np.maximum(0, np.sum(cum <= target, axis=1) - 1)
        elif method in ("online", "full_feedback"):
            upd = last[:, j]
            if upd.any():
                g[upd] = bound_choice(m, upd)
        elif method == "batch" and j == k - 1:
            g = bound_choice(m, np.ones(S, bool))
        elif method == "online_aci":
            # unbiased error signal on answered scans: wrong and audited / rho
            signal = np.where(lab & ans, wrong[:, j] / rho, 0.0)
            lam = np.where(ans, lam + gamma * (eps - signal) * G, lam)
            # deferred scans in the band just above the cut-off (the next
            # ACI_BAND share of scans seen so far): label read anyway, weight 1
            cs = np.cumsum(seen[:, :G], axis=1)
            target = cs[rows, g] + max(1.0, ACI_BAND * (j + 1))
            top = np.where((cs >= target[:, None]).any(1),
                           np.argmax(cs >= target[:, None], axis=1), G - 1)
            near = ~ans & (bj > g) & (bj <= top)
            lam = np.where(near, lam + gamma * (eps - wrong[:, j]) * G, lam)
            lam = np.clip(lam, 0, G - 1)
            g = lam.astype(int)

    if method == "batch":
        audited[:, :k] = True                              # read only to set the cut-off
    return {"answered": answered, "wrong_answered": answered & wrong, "read": read,
            "used": used, "audited": audited, "cutoff": cutoff}


# ---- metrics ----------------------------------------------------------------------

STREAM_METRICS = ("answered_share", "answered_last100", "error_among_answered",
                  "errors_passed", "violation", "answered_nothing", "labels_used",
                  "extra_reads", "settle_scan", "gap_to_oracle")


def stream_metrics(res: dict, eps: float, oracle_share: np.ndarray | None = None) -> dict:
    """Per-stream metrics (arrays of length S)."""
    a, wa = res["answered"], res["wrong_answered"]
    S, L = a.shape
    n_ans = a.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        err = np.where(n_ans > 0, wa.sum(1) / np.maximum(n_ans, 1), np.nan)
    win = min(100, L)
    # settle: first scan after which the cut-off stays within 5 grid steps
    # (about 5% of Spanish validation scans) of its final value; 0 if fixed
    c = res["cutoff"]
    off = np.abs(c - c[:, -1:]) > 5
    settle = np.where(off.any(1), L - np.argmax(np.flip(off, 1), axis=1), 0).astype(float)
    out = {"answered_share": a.mean(1), "answered_last100": a[:, -win:].mean(1),
           "error_among_answered": err, "errors_passed": wa.sum(1).astype(float),
           "violation": np.where(np.isnan(err), 0.0, (err > eps).astype(float)),
           # streams that answered nothing have no error rate and no violation:
           # safe but useless, so they are counted separately
           "answered_nothing": (n_ans == 0).astype(float),
           # labels the method learned from, and scans read only so it could learn
           "labels_used": res["used"].sum(1).astype(float),
           "extra_reads": res["audited"].sum(1).astype(float),
           "settle_scan": settle}
    if oracle_share is not None:
        out["gap_to_oracle"] = oracle_share - out["answered_share"]
    return out
