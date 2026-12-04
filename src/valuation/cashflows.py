"""Cash-flow schedule generation (backward from maturity, EOM aware)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np

from .daycount import DayCount, add_months, days_between, days_in_month, year_fraction
from .instruments import Bond


@dataclass(frozen=True)
class Schedule:
    prev_coupon: date
    next_coupon: date
    n_remaining: int
    exponents: np.ndarray      # discount exponents in coupon periods, one per cash flow
    cashflows: np.ndarray      # cash flow per 100 face, aligned with exponents
    accrued: float             # accrued interest per 100 face
    freq: int
    years_to_maturity: float


def _is_eom(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


@lru_cache(maxsize=8192)
def build_schedule(bond: Bond, settle: date) -> Schedule:
    """Regular-period schedule. Coupon paid on ``settle`` is excluded (ex-coupon)."""
    if settle >= bond.maturity:
        raise ValueError("bond has matured on or before settlement date")
    step = 12 // bond.freq
    eom = _is_eom(bond.maturity)
    anchor = bond.maturity.day

    def cpn(k: int) -> date:
        return add_months(bond.maturity, -k * step, eom=eom, anchor_day=anchor)

    k = 0
    while cpn(k) > settle:
        k += 1
    prev, nxt = cpn(k), cpn(k - 1)         # k >= 1 because maturity > settle
    n = k

    period_days = days_between(prev, nxt, bond.basis)
    elapsed = days_between(prev, settle, bond.basis)
    frac_elapsed = elapsed / period_days
    w = 1.0 - frac_elapsed                 # fraction of current period still to run

    coupon_cf = bond.face * bond.coupon / bond.freq
    cfs = np.full(n, coupon_cf)
    cfs[-1] += bond.redemption
    exps = w + np.arange(n, dtype=float)

    if bond.basis is DayCount.ACT_365F:
        accrued = bond.face * bond.coupon * (settle - prev).days / 365.0
    else:
        accrued = coupon_cf * frac_elapsed

    ytm_years = year_fraction(settle, bond.maturity, DayCount.ACT_ACT_ISDA)
    cfs.setflags(write=False)
    exps.setflags(write=False)
    return Schedule(prev, nxt, n, exps, cfs, float(accrued), bond.freq, ytm_years)
