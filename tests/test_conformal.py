import numpy as np
import pytest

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


def test_presorted_conformal_cache_matches_direct_lookup():
    from valuation.conformal import MondrianCQR
    rng = np.random.default_rng(17)
    y, lo, hi = rng.normal(size=250), rng.normal(-1.0, 0.2, size=250), rng.normal(1.0, 0.2, size=250)
    w = rng.uniform(0.2, 4.0, size=250)
    w_t = rng.uniform(0.2, 4.0, size=30)
    c = ConformalCQR(0.1).calibrate(y, lo, hi, w_cal=w)
    assert hasattr(c, "_s_sorted") and hasattr(c, "_cum")
    q_ref, _ = weighted_conformal_quantile(c.scores, w, w_t, 0.1)
    assert np.allclose(c.correction(w_test=w_t), q_ref)

    g = rng.integers(0, 3, size=250)
    g_t = rng.integers(0, 3, size=30)
    m = MondrianCQR(0.1, edges=None, min_bucket=20).calibrate(y, lo, hi, w_cal=w, groups=g)
    assert hasattr(m, "_bucket_cache")
    q_m = m.correction(w_test=w_t, groups=g_t)
    for b in range(3):
        sel = g == b
        ref_b, _ = weighted_conformal_quantile(m.scores[sel], w[sel], w_t[g_t == b], 0.1)
        assert np.allclose(q_m[g_t == b], ref_b)


def test_invalid_alpha_rejected():
    import pytest
    for bad in (0.0, -0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="alpha"):
            ConformalCQR(bad)


def test_conformal_stream_update_and_max_window():
    rng = np.random.default_rng(21)
    y = rng.normal(size=120)
    lo, hi = np.full(120, -1.0), np.full(120, 1.0)
    c = ConformalCQR(0.1).calibrate(y[:40], lo[:40], hi[:40])
    c.update(y[40:80], lo[40:80], hi[40:80], max_window=50)
    c.update(y[80:], lo[80:], hi[80:], max_window=50)
    ref = ConformalCQR(0.1).calibrate(y[-50:], lo[-50:], hi[-50:])
    assert len(c.scores) == 50
    assert np.allclose(c.correction(), ref.correction())


def test_effective_sample_size_properties():
    from valuation.conformal import effective_sample_size
    assert effective_sample_size(np.ones(100)) == pytest.approx(100.0)
    skewed = np.r_[np.full(99, 0.01), 100.0]
    assert 1.0 <= effective_sample_size(skewed) < 1.05
    assert effective_sample_size(np.array([])) == 0.0


def test_density_ratio_oof_weights_bounded_and_finite():
    from valuation.conformal import DensityRatio
    rng = np.random.default_rng(7)
    X_s = np.column_stack([rng.integers(1, 9, 200), rng.integers(0, 6, 200), rng.normal(0, 1, (200, 9))])
    X_t = np.column_stack([rng.integers(1, 9, 200), rng.integers(0, 6, 200), rng.normal(1.5, 1, (200, 9))])
    dr = DensityRatio(w_min=0.05, w_max=20.0)
    w_oof = dr.fit_oof(X_s, X_t, n_splits=5, seed=7)
    assert w_oof.shape == (200,)
    assert np.isfinite(w_oof).all()
    assert np.all((w_oof >= 0.05) & (w_oof <= 20.0))
