"""Split conformal prediction sets for the four fetal planes.

A prediction set holds every plane the model cannot rule out. It is fitted on
Spanish validation images (the calibration set) so that, IF the test images
are exchangeable with them, the true plane is in the set for at least 1 - alpha
of images. In Africa that assumption is broken; how far coverage falls, and how
much the sets grow, is what we measure.

Three ways of building the set, all from the model's probabilities p (N, 4):

  lac        Least Ambiguous set-valued Classifier (Sadinle et al. 2019).
             Score of the true plane: 1 - p_y. Set: every plane with
             1 - p_k <= qhat. Smallest sets on average.
  aps        Adaptive Prediction Sets (Romano et al. 2020). Planes are added
             in order of probability until the probability mass reaches qhat.
             Score of the true plane: the mass ranked above it plus u times
             its own, u uniform on [0, 1] per image. Without u, with only 4
             planes, the sets over-cover badly (99.6% at a 90% target in the
             tests). u is drawn from fixed seeds, so results are
             reproducible, with separate streams for calibration and test
             images, so that no test image shares its u with a calibration
             image (which would break exchangeability).
  lac_class  LAC with one qhat per plane, each fitted on the calibration
             images of that plane (class-conditional, "Mondrian"), so
             coverage holds for each plane separately, not only on average.

qhat is the k-th smallest calibration score, k = ceil((n + 1)(1 - alpha))
(the finite-sample correction); if k > n, qhat is infinite and every set is
the full set. With 60 abdomen images in Spanish validation, lac_class at
alpha 0.01 needs k = 61 > 60, so abdomen is in every set at that target.

Every set always keeps the model's top plane (as in the APS authors' code,
allow_zero_sets=False). Our models are about 99.5% accurate in Spain, so at
any alpha above their error rate the plain sets would reach 1 - alpha by
emptying sets of images the model gets right, which says nothing. Adding the
top plane can only raise coverage, so the guarantee still holds; coverage in
Spain is then at least the model's accuracy, and the question is whether
coverage holds in Africa, where accuracy falls below the target.

A set with exactly one plane is an answer; a set with two or more planes is
deferred to a clinician.

Invalid rows (non-finite outputs, e.g. FP16 overflow, NaN probabilities) get
the full set: always deferred, and still counted in coverage. In calibration
they get the largest possible score (1), which can only make sets larger.

Nothing here is fitted on African images.
"""
import numpy as np

N_CLASSES = 4
METHODS = ("lac", "aps", "lac_class")
APS_SEED = 2026
CAL_STREAM, TEST_STREAM = 0, 1


def _uniform(n: int, stream: int) -> np.ndarray:
    """Per-image u for aps: reproducible, and independent between streams."""
    return np.random.default_rng([APS_SEED, stream]).uniform(size=n)


def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1 - alpha) quantile of the calibration scores."""
    s = np.sort(np.asarray(cal_scores, dtype=np.float64))
    n = len(s)
    # the k-th smallest score, k = ceil((n + 1)(1 - alpha)); the small offset
    # stops rounding (10 * 0.7 = 7.000000000000001) from moving k up by one
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    if n == 0 or k > n:
        return np.inf
    return float(s[k - 1])


def _valid(probs: np.ndarray) -> np.ndarray:
    return np.isfinite(probs).all(axis=1)


def _mass_above(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each image and plane: the probability mass ranked above it (before)
    and including it (through). Ties are broken by plane index, the same way
    in calibration and in test, so the scores are deterministic."""
    order = np.argsort(-probs, axis=1, kind="stable")
    sorted_p = np.take_along_axis(probs, order, axis=1)
    through_sorted = np.cumsum(sorted_p, axis=1)
    before_sorted = through_sorted - sorted_p
    before = np.empty_like(probs)
    through = np.empty_like(probs)
    np.put_along_axis(before, order, before_sorted, axis=1)
    np.put_along_axis(through, order, through_sorted, axis=1)
    return before, through


def scores_true(probs: np.ndarray, y: np.ndarray, method: str) -> np.ndarray:
    """Nonconformity score of the true plane for each calibration image."""
    ok = _valid(probs)
    p = np.where(ok[:, None], probs, 1.0 / N_CLASSES)
    rows = np.arange(len(y))
    if method in ("lac", "lac_class"):
        s = 1.0 - p[rows, y]
    elif method == "aps":
        s = _mass_above(p)[0][rows, y] + _uniform(len(y), CAL_STREAM) * p[rows, y]
    else:
        raise ValueError(method)
    return np.where(ok, s, 1.0)                       # invalid: largest score


def fit(cal_probs: np.ndarray, cal_y: np.ndarray, method: str, alpha: float) -> np.ndarray:
    """qhat per plane, shape (4,). For lac and aps all four entries are equal."""
    s = scores_true(cal_probs, cal_y, method)
    if method == "lac_class":
        return np.array([conformal_quantile(s[cal_y == k], alpha) for k in range(N_CLASSES)])
    return np.full(N_CLASSES, conformal_quantile(s, alpha))


def predict_sets(probs: np.ndarray, qhat: np.ndarray, method: str) -> np.ndarray:
    """Boolean (N, 4): True where the plane is in the set."""
    ok = _valid(probs)
    p = np.where(ok[:, None], probs, 1.0 / N_CLASSES)
    if method in ("lac", "lac_class"):
        sets = (1.0 - p) <= qhat[None, :]
    elif method == "aps":
        sets = _mass_above(p)[0] + _uniform(len(p), TEST_STREAM)[:, None] * p <= qhat[None, :]
    else:
        raise ValueError(method)
    sets[np.arange(len(p)), p.argmax(1)] = True          # never empty: keep the top plane
    sets[~ok] = True                                   # invalid: full set, always deferred
    return sets


# ---- per-image quantities and metrics -----------------------------------------
# Metrics are ratios of sums over images, so one patient-level bootstrap
# resample is just a weighted sum of these per-image columns.

PER_IMAGE = ("n", "covered", "size", "singleton", "singleton_wrong",
             "argmax_wrong", "matched_answered", "matched_wrong",
             *(f"covered_{k}" for k in range(N_CLASSES)),
             *(f"count_{k}" for k in range(N_CLASSES)))


def per_image(sets: np.ndarray, y: np.ndarray, pred: np.ndarray,
              matched_answered: np.ndarray) -> np.ndarray:
    """Columns of PER_IMAGE for every image, shape (N, len(PER_IMAGE)).

    pred: the model's top plane (-1 for invalid rows), used for errors
          among all images (the same definition as T7's errors_passed).
    matched_answered: images the usual confidence-threshold deferral answers
          when its threshold is set to answer the same share of Spanish
          validation images as the conformal sets do.
    """
    n = len(y)
    rows = np.arange(n)
    size = sets.sum(1)
    singleton = size == 1
    single_plane = sets.argmax(1)                      # the plane, where size == 1
    covered = sets[rows, y]
    argmax_wrong = pred != y
    cols = [np.ones(n), covered, size, singleton,
            singleton & (single_plane != y), argmax_wrong,
            matched_answered, matched_answered & argmax_wrong]
    cols += [covered & (y == k) for k in range(N_CLASSES)]
    cols += [y == k for k in range(N_CLASSES)]
    return np.column_stack(cols).astype(np.float64)


METRICS = ("coverage", "mean_set_size", "singleton_rate",
           "singleton_error", "errors_passed", "matched_answered",
           "matched_error", "matched_errors_passed",
           *(f"coverage_class_{k}" for k in range(N_CLASSES)))


def metrics_from_sums(s: np.ndarray) -> np.ndarray:
    """METRICS from column sums of per_image (last axis = PER_IMAGE)."""
    c = {name: s[..., i] for i, name in enumerate(PER_IMAGE)}

    def ratio(a, b):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)

    out = [ratio(c["covered"], c["n"]), ratio(c["size"], c["n"]),
           ratio(c["singleton"], c["n"]),
           ratio(c["singleton_wrong"], c["singleton"]),
           # wrong answers let through, over all images the model gets wrong;
           # 0 when the model gets nothing wrong (as T7's errors_passed)
           np.where(c["argmax_wrong"] > 0, ratio(c["singleton_wrong"], c["argmax_wrong"]), 0.0),
           ratio(c["matched_answered"], c["n"]),
           ratio(c["matched_wrong"], c["matched_answered"]),
           np.where(c["argmax_wrong"] > 0, ratio(c["matched_wrong"], c["argmax_wrong"]), 0.0)]
    out += [ratio(c[f"covered_{k}"], c[f"count_{k}"]) for k in range(N_CLASSES)]
    return np.stack(out, axis=-1)
