"""Deterministic bond maths: price <-> yield, duration, convexity.

Conventions: periodic compounding at the bond's coupon frequency; regular-period
fractional discounting (exponent = w + k, w = fraction of current period remaining);
clean price = dirty price - accrued interest; all prices per 100 face.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .cashflows import Schedule

YIELD_FLOOR_FACTOR = 0.999  # y/f must stay > -1


def _base(s: Schedule, y):
    base = 1.0 + np.asarray(y, dtype=float) / s.freq
    if np.any(base <= 0):
        raise ValueError("yield too negative: 1 + y/f must be positive")
    return base


def dirty_from_yield(s: Schedule, y: float) -> float:
    return float(np.sum(s.cashflows * _base(s, y) ** (-s.exponents)))


def clean_from_yield(s: Schedule, y: float) -> float:
    return dirty_from_yield(s, y) - s.accrued


def clean_from_yields(s: Schedule, ys) -> np.ndarray:
    """Vectorised clean price for an array of yields (shape (m,))."""
    ys = np.atleast_1d(np.asarray(ys, dtype=float))
    base = _base(s, ys)[:, None]
    dirty = (s.cashflows[None, :] * base ** (-s.exponents[None, :])).sum(axis=1)
    return dirty - s.accrued


def yield_from_clean(s: Schedule, clean: float, lo: float | None = None, hi: float = 3.0) -> float:
    """Solve price(y) = clean with Brent's method. Price is strictly decreasing in y."""
    lo = -s.freq * YIELD_FLOOR_FACTOR if lo is None else lo
    f = lambda y: clean_from_yield(s, y) - clean
    if f(lo) < 0 or f(hi) > 0:
        raise ValueError("price outside solvable yield bracket")
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))


def macaulay_duration(s: Schedule, y: float) -> float:
    pv = s.cashflows * _base(s, y) ** (-s.exponents)
    return float(np.sum(pv * s.exponents / s.freq) / pv.sum())


def modified_duration(s: Schedule, y: float) -> float:
    return macaulay_duration(s, y) / float(_base(s, y))


def convexity(s: Schedule, y: float) -> float:
    b = float(_base(s, y))
    pv = s.cashflows * b ** (-s.exponents)
    t = s.exponents
    return float(np.sum(pv * t * (t + 1)) / (s.freq ** 2 * b ** 2 * pv.sum()))
