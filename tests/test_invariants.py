"""System-level invariants (what the Yubi spec calls 'empirical proof')."""
import numpy as np
import pytest

from valuation.cashflows import build_schedule
from valuation.engine import Valuer
from valuation.features import build_features
from valuation.metrics import coverage
from valuation.synthetic import BondRecord, generate_universe


def test_interval_ordering_in_spread_and_price(fitted):
    u, X, y, v = fitted
    out = v.value(u.records[:400])
    for o in out:
        assert 0.0 <= o.spread_lo_bps <= o.spread_pt_bps <= o.spread_hi_bps
        assert o.price_lo <= o.price_pt <= o.price_hi
        assert np.isfinite([o.price_lo, o.price_pt, o.price_hi]).all()


def test_price_space_coverage_equals_spread_space_coverage(fitted):
    u, X, y, v = fitted
    idx = np.flatnonzero(~u.observed)[:500]
    lo, med, hi, _ = v.predict_spreads(X[idx])
    px = v.spreads_to_prices([u.schedules[i] for i in idx], lo, med, hi)
    true = v.spreads_to_prices([u.schedules[i] for i in idx], y[idx], y[idx], y[idx])[:, 1]
    assert coverage(y[idx], lo, hi) == pytest.approx(coverage(true, px[:, 0], px[:, 2]), abs=1e-12)


def test_no_quantile_crossing(fitted):
    u, X, y, v = fitted
    for a in (0.1, 0.2, 0.5):
        lo, med, hi = v.bank.interval(X[:1000], a)
        assert np.all(lo <= med) and np.all(med <= hi)


def test_out_of_sample_coverage_near_nominal(fitted):
    """Fresh universe (new seed): coverage must not be hard-coded to the training data."""
    _, _, _, v = fitted
    u2 = generate_universe(4000, seed=999)
    X2, y2 = build_features(u2.records, u2.schedules, u2.curve), u2.true_spread_bps
    obs = np.flatnonzero(u2.observed)
    lo, _, hi, _ = v.predict_spreads(X2[obs])
    assert 0.84 <= coverage(y2[obs], lo, hi) <= 0.96


def test_intervals_wider_for_illiquid_bonds(fitted):
    u, X, y, v = fitted
    lo, _, hi, _ = v.predict_spreads(X)
    liq = X[:, 7]
    w = hi - lo
    assert w[liq > np.quantile(liq, 0.75)].mean() > w[liq < np.quantile(liq, 0.25)].mean()


def test_determinism_same_seed_identical_output():
    outs = []
    for _ in range(2):
        u = generate_universe(1500, seed=5)
        X, y = build_features(u.records, u.schedules, u.curve), u.true_spread_bps
        obs = np.flatnonzero(u.observed)
        h = len(obs) // 2
        v = Valuer(u.curve, u.settle, 0.1, 5).fit(X[obs[:h]], y[obs[:h]], X[obs[h:]], y[obs[h:]])
        outs.append([o.price_pt for o in v.value(u.records[:20])])
    assert outs[0] == outs[1]


def test_different_seeds_give_different_data():
    a, b = generate_universe(500, 1), generate_universe(500, 2)
    assert not np.allclose(a.true_spread_bps, b.true_spread_bps)


def test_monotone_price_in_spread(fitted):
    u, *_ , v = fitted
    s = u.schedules[0]
    spreads = np.linspace(0, 800, 50)
    px = [v.spreads_to_prices([s], [x], [x], [x])[0, 1] for x in spreads]
    assert np.all(np.diff(px) < 0)


def test_extrapolation_flagged_for_out_of_range_bond(fitted):
    from datetime import timedelta
    from valuation.instruments import Bond
    u, *_ , v = fitted
    rec = u.records[0]
    far = BondRecord(Bond(u.settle + timedelta(days=40 * 365), 0.09, 2), 8, 5, 100.0, 0, 300.0, 0)
    near = BondRecord(Bond(u.settle + timedelta(days=5 * 365), 0.09, 2), 4, 1, 500.0, 1, 10.0, 10)
    out = v.value([far, near])
    assert out[0].in_support is False and out[1].in_support is True
    assert np.isfinite(out[0].price_pt)


def test_short_dated_and_zero_coupon_edge_cases(fitted):
    from datetime import timedelta
    from valuation.instruments import Bond
    u, *_ , v = fitted
    recs = [BondRecord(Bond(u.settle + timedelta(days=d), c, 2), 5, 1, 300.0, 0, 90.0, 1)
            for d, c in ((3, 0.08), (20, 0.0), (400, 0.0))]
    for o in v.value(recs):
        assert 80 < o.price_lo <= o.price_pt <= o.price_hi < 120


def test_recalibration_restores_coverage_under_regime_shift(fitted):
    u, X, y, v = fitted
    us = generate_universe(4000, seed=77, regime="stress")
    Xs, ys = build_features(us.records, us.schedules, us.curve), us.true_spread_bps
    obs = np.flatnonzero(us.observed)
    fresh, rest = obs[:400], np.setdiff1d(np.arange(len(ys)), obs[:400])
    v2 = Valuer(us.curve, us.settle, 0.1, 0)
    v2.bank, v2.conformal = v.bank, v.conformal
    before = coverage(ys[rest], *v2.predict_spreads(Xs[rest])[::2])
    v2.recalibrate(Xs[fresh], ys[fresh])
    after = coverage(ys[rest], *v2.predict_spreads(Xs[rest])[::2])
    assert after >= before and after >= 0.88


def test_predict_spreads_preserves_ordering_with_negative_labels():
    from datetime import date
    from valuation.curve import NelsonSiegel
    v = Valuer(NelsonSiegel(), date(2026, 12, 1), alpha=0.10, seed=0)
    X_tr = np.tile([1, 0, 5.0, 0.05, -200.0, 2.5, 1, 1.0, 2.0, 0.0, 0.07], (100, 1))
    y_tr = np.full(100, -10.0)
    v.fit(X_tr, y_tr, X_tr[:50], y_tr[:50])
    lo, med, hi, _ = v.predict_spreads(X_tr[:5])
    assert np.all((0.0 <= lo) & (lo <= med) & (med <= hi))


def test_vectorised_spreads_to_prices_matches_scalar(fitted):
    from valuation.pricing import clean_from_yields
    u, X, _, v = fitted
    idx = list(range(120))
    scheds = [u.schedules[i] for i in idx]
    lo, med, hi, _ = v.predict_spreads(X[idx])
    batch = v.spreads_to_prices(scheds, lo, med, hi)
    scalar = np.vstack([
        clean_from_yields(s, float(v.curve.rate(s.years_to_maturity)) + np.array([hi[k], med[k], lo[k]]) / 1e4)
        for k, s in enumerate(scheds)
    ])
    assert np.allclose(batch, scalar, atol=1e-12)
    assert v.spreads_to_prices([], np.array([]), np.array([]), np.array([])).shape == (0, 3)


def test_valuer_save_and_load_roundtrip(fitted, tmp_path):
    u, _, _, v = fitted
    p = tmp_path / "valuer.joblib"
    v.save(p)
    v2 = Valuer.load(p)
    assert v.value(u.records[:50]) == v2.value(u.records[:50])


def test_arbitrary_alpha_supported_and_invalid_rejected(fitted):
    from datetime import date
    from valuation.curve import NelsonSiegel
    u, X, y, v = fitted
    lo, med, hi = v.bank.interval(X[:30], 0.12)
    assert np.all((lo <= med) & (med <= hi))
    obs = np.flatnonzero(u.observed)
    h = len(obs) // 2
    v12 = Valuer(u.curve, u.settle, alpha=0.12, seed=11).fit(X[obs[:h]], y[obs[:h]], X[obs[h:]], y[obs[h:]])
    lo2, med2, hi2, _ = v12.predict_spreads(X[:30])
    assert np.all((0.0 <= lo2) & (lo2 <= med2) & (med2 <= hi2))
    with pytest.raises(ValueError, match="alpha"):
        Valuer(NelsonSiegel(), date(2026, 12, 1), alpha=1.2)


def test_monotone_spread_vs_rating(fitted):
    _, X, _, v = fitted
    base_row = np.median(X, axis=0)
    for sec in range(6):
        grid = np.tile(base_row, (8, 1))
        grid[:, 0] = np.arange(1, 9, dtype=float)
        grid[:, 1] = float(sec)
        _, med, _, _ = v.predict_spreads(grid)
        assert np.all(np.diff(med) >= -1e-12)


def test_in_support_flags_extreme_size_and_coupon(fitted):
    from datetime import timedelta
    from valuation.instruments import Bond
    u, *_ , v = fitted
    tiny_size = BondRecord(Bond(u.settle + timedelta(days=5 * 365), 0.09, 2), 4, 1, 0.5, 1, 10.0, 10)
    huge_cpn = BondRecord(Bond(u.settle + timedelta(days=5 * 365), 0.45, 2), 4, 1, 500.0, 1, 10.0, 10)
    out = v.value([tiny_size, huge_cpn])
    assert out[0].in_support is False and out[1].in_support is False
