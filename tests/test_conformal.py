import numpy as np

from valuation.conformal import ConformalCQR, cqr_scores, weighted_conformal_quantile


def _reference_quantile(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha) - 1e-9))
    return np.sort(scores)[min(k, n) - 1]


def test_uniform_weights_equal_standard_split_conformal():
    rng = np.random.default_rng(0)
    for n in (9, 10, 57, 500):
        s = rng.normal(size=n)
        q, _ = weighted_conformal_quantile(s, np.ones(n), np.ones(1), 0.1)
        assert q[0] == _reference_quantile(s, 0.1)


def test_finite_sample_marginal_coverage_exchangeable():
    rng = np.random.default_rng(1)
    hits, trials = 0, 3000
    for _ in range(trials):
        y = rng.standard_t(4, size=101)                      # 100 calibration + 1 test
        c = ConformalCQR(0.1).calibrate(y[:100], np.zeros(100) - 1, np.zeros(100) + 1)
        lo, hi = c.widen(np.array([-1.0]), np.array([1.0]))
        hits += (lo[0] <= y[100] <= hi[0])
    assert hits / trials >= 0.9 - 0.02                       # guarantee: >= 1 - alpha (MC tolerance)


def test_quantile_monotone_in_alpha():
    s = np.random.default_rng(2).normal(size=300)
    qs = [weighted_conformal_quantile(s, np.ones(300), np.ones(1), a)[0][0] for a in (0.3, 0.2, 0.1, 0.05)]
    assert qs == sorted(qs)


def test_heavier_test_weight_never_shrinks_interval():
    s = np.random.default_rng(3).normal(size=200)
    w = np.random.default_rng(4).uniform(0.5, 2, size=200)
    q, _ = weighted_conformal_quantile(s, w, np.array([0.1, 1.0, 10.0]), 0.1)
    assert q[0] <= q[1] <= q[2]


def test_scores_sign_convention():
    assert cqr_scores(5, 1, 4) == 1          # above the interval: positive
    assert cqr_scores(2, 1, 4) == -1         # inside: negative (distance to nearest edge)
    assert cqr_scores(0, 1, 4) == 1          # below


def test_cqr_widen_never_inverts_when_correction_negative():
    from valuation.conformal import MondrianCQR
    y_cal = np.linspace(-1.0, 1.0, 60)
    c = ConformalCQR(0.1).calibrate(y_cal, np.full(60, -10.0), np.full(60, 10.0))
    lo, hi = c.widen(np.array([4.0]), np.array([6.0]))
    assert lo[0] <= hi[0]

    m = MondrianCQR(0.1, edges=None).calibrate(y_cal, np.full(60, -10.0), np.full(60, 10.0), groups=np.zeros(60, int))
    mlo, mhi = m.widen(np.array([4.0]), np.array([6.0]), groups=np.array([0]))
    assert mlo[0] <= mhi[0]
