from datetime import date

import pytest

from valuation.cashflows import build_schedule
from valuation.daycount import DayCount, add_months, days_between, year_fraction
from valuation.instruments import Bond


def test_30e360_known_values():
    assert days_between(date(2026, 1, 31), date(2026, 3, 31), DayCount.THIRTY_E_360) == 60
    assert days_between(date(2026, 1, 15), date(2026, 7, 15), DayCount.THIRTY_E_360) == 180


def test_act_act_isda_leap_year_split():
    # 2023-07-01 -> 2024-07-01 : 184/365 + 182/366
    yf = year_fraction(date(2023, 7, 1), date(2024, 7, 1), DayCount.ACT_ACT_ISDA)
    assert yf == pytest.approx(184 / 365 + 182 / 366)


def test_act365f():
    assert year_fraction(date(2026, 1, 1), date(2027, 1, 1), DayCount.ACT_365F) == pytest.approx(1.0)


def test_add_months_eom_and_clipping():
    assert add_months(date(2026, 8, 31), -6, eom=True) == date(2026, 2, 28)
    assert add_months(date(2026, 8, 31), -6, eom=False, anchor_day=31) == date(2026, 2, 28)
    assert add_months(date(2026, 1, 31), 1, eom=False) == date(2026, 2, 28)


def test_schedule_counts_and_redemption():
    b = Bond(date(2030, 6, 15), 0.08, 2)
    s = build_schedule(b, date(2026, 12, 1))
    assert s.prev_coupon == date(2026, 6, 15) and s.next_coupon == date(2026, 12, 15)
    assert s.n_remaining == 8
    assert s.cashflows[-1] == pytest.approx(104.0) and s.cashflows[0] == pytest.approx(4.0)


def test_settle_on_coupon_date_has_zero_accrual():
    s = build_schedule(Bond(date(2030, 6, 15), 0.08, 2), date(2026, 12, 15))
    assert s.accrued == 0.0 and s.exponents[0] == pytest.approx(1.0)


def test_matured_bond_rejected():
    with pytest.raises(ValueError):
        build_schedule(Bond(date(2026, 1, 1), 0.05, 2), date(2026, 12, 1))


def test_invalid_bond_rejected():
    with pytest.raises(ValueError):
        Bond(date(2030, 1, 1), 0.05, 3)
    with pytest.raises(ValueError):
        Bond(date(2030, 1, 1), -0.01, 2)


def test_bond_basis_is_always_a_real_enum_member():
    """Regression: rng.choice over a str-Enum once returned numpy strings, silently breaking `is` checks."""
    import numpy as np
    from valuation.synthetic import generate_universe
    b = Bond(date(2030, 6, 15), 0.08, 2, np.str_("30E/360"))
    assert b.basis is DayCount.THIRTY_E_360
    u = generate_universe(300, seed=3)
    assert all(isinstance(r.bond.basis, DayCount) for r in u.records)
    assert {r.bond.basis for r in u.records} == set(DayCount)
    with pytest.raises(ValueError):
        Bond(date(2030, 6, 15), 0.08, 2, "BOGUS")


def test_build_schedule_is_cached_and_readonly():
    b = Bond(date(2031, 6, 15), 0.085, 2)
    s1 = build_schedule(b, date(2026, 12, 1))
    s2 = build_schedule(b, date(2026, 12, 1))
    assert s1 is s2
    assert not s1.exponents.flags.writeable and not s1.cashflows.flags.writeable
