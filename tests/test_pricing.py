from datetime import date

import numpy as np
import pytest

from valuation.cashflows import build_schedule
from valuation.daycount import DayCount
from valuation.instruments import Bond
from valuation.pricing import (clean_from_yield, clean_from_yields, convexity, dirty_from_yield,
                               modified_duration, yield_from_clean)

SETTLE = date(2026, 12, 15)


def test_par_bond_on_coupon_date_prices_at_par():
    for freq in (1, 2, 4, 12):
        s = build_schedule(Bond(date(2031, 12, 15), 0.09, freq), SETTLE)
        assert clean_from_yield(s, 0.09) == pytest.approx(100.0, abs=1e-9)


def test_zero_coupon_closed_form():
    s = build_schedule(Bond(date(2031, 12, 15), 0.0, 1), SETTLE)
    assert clean_from_yield(s, 0.07) == pytest.approx(100 / 1.07 ** 5, rel=1e-12)


def test_price_strictly_decreasing_in_yield():
    s = build_schedule(Bond(date(2033, 3, 31), 0.0825, 2, DayCount.ACT_ACT_ISDA), date(2026, 12, 1))
    ys = np.linspace(-0.05, 0.40, 200)
    px = clean_from_yields(s, ys)
    assert np.all(np.diff(px) < 0)


def test_vectorised_matches_scalar():
    s = build_schedule(Bond(date(2031, 1, 10), 0.1, 4), date(2026, 12, 1))
    ys = np.array([0.03, 0.08, 0.15])
    assert np.allclose(clean_from_yields(s, ys), [clean_from_yield(s, y) for y in ys], atol=1e-12)


@pytest.mark.parametrize("basis", list(DayCount))
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_price_yield_roundtrip(basis, freq):
    s = build_schedule(Bond(date(2032, 9, 30), 0.0775, freq, basis), date(2026, 12, 1))
    for y in (-0.01, 0.02, 0.0775, 0.19):
        assert yield_from_clean(s, clean_from_yield(s, y)) == pytest.approx(y, abs=1e-10)


def test_accrued_bounded_by_one_coupon():
    rng = np.random.default_rng(0)
    for _ in range(200):
        d = date(2026, 12, 1)
        mat = date.fromordinal(d.toordinal() + int(rng.integers(30, 4000)))
        b = Bond(mat, 0.08, int(rng.choice([1, 2, 4])), DayCount(rng.choice([e.value for e in DayCount])))
        s = build_schedule(b, d)
        assert 0.0 <= s.accrued <= 100 * 0.08 / b.freq * 1.0083 + 1e-9


def test_duration_predicts_price_change():
    s = build_schedule(Bond(date(2031, 12, 15), 0.08, 2), SETTLE)
    y, dy = 0.08, 1e-5
    d = modified_duration(s, y)
    num = -(dirty_from_yield(s, y + dy) - dirty_from_yield(s, y - dy)) / (2 * dy) / dirty_from_yield(s, y)
    assert d == pytest.approx(num, rel=1e-6)
    assert convexity(s, y) > 0


def test_extremely_negative_yield_rejected():
    s = build_schedule(Bond(date(2031, 12, 15), 0.08, 2), SETTLE)
    with pytest.raises(ValueError):
        clean_from_yield(s, -2.5)


def test_unsolvable_price_rejected():
    s = build_schedule(Bond(date(2031, 12, 15), 0.08, 2), SETTLE)
    with pytest.raises(ValueError):
        yield_from_clean(s, 0.0)
