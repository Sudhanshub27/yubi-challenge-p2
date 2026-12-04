"""Synthetic bond universe with a *hidden* credit-spread data-generating process.

The generator is the ground truth used only for evaluation; models never see it.
Labels exist only for bonds that traded recently (selection depends on liquidity),
which creates exactly the covariate shift that makes illiquid valuation hard.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from .cashflows import Schedule, build_schedule
from .curve import NelsonSiegel
from .daycount import DayCount
from .instruments import Bond

RATINGS = ["AAA", "AA+", "AA", "A", "BBB", "BB", "B", "CCC"]   # index 1..8 in features
SECTORS = ["Banking", "NBFC", "Infra", "Power", "Manufacturing", "RealEstate"]
BASE_BPS = np.array([35, 55, 80, 125, 190, 300, 450, 700], dtype=float)
SECTOR_ADJ = np.array([-10, 15, 10, -5, 5, 40], dtype=float)
SETTLE = date(2026, 12, 1)


@dataclass(frozen=True)
class BondRecord:
    bond: Bond
    rating: int              # 1..8
    sector: int              # 0..5
    issue_size_cr: float
    secured: int
    days_since_trade: float
    trades_30d: int


@dataclass
class Universe:
    records: list[BondRecord]
    schedules: list[Schedule]
    curve: NelsonSiegel
    settle: date
    true_spread_bps: np.ndarray
    observed: np.ndarray     # True => has a recent trade => label usable for training


def _sample_covariates(rng: np.random.Generator, n: int):
    rating = rng.choice(np.arange(1, 9), size=n, p=[.05, .10, .15, .25, .22, .13, .07, .03])
    sector = rng.integers(0, len(SECTORS), size=n)
    mat = rng.uniform(0.4, 12.0, size=n)
    size = np.clip(np.exp(rng.normal(np.log(500), 1.0, size=n)), 25, 20000)
    secured = rng.binomial(1, 0.45, size=n)
    days = np.minimum(365.0, np.exp(rng.normal(2.6, 1.2, size=n)))
    trades = rng.poisson(25.0 / (1.0 + days / 5.0))
    liq = np.log1p(days)
    return rating, sector, mat, size, secured, days, trades, liq


def _assemble_universe(rng: np.random.Generator, n: int, curve: NelsonSiegel, settle: date,
                       spread: np.ndarray, mat, rating, sector, size, secured, days, trades, liq) -> Universe:
    gov = curve.rate(mat)
    coupon = np.clip(gov + spread / 1e4 + rng.normal(0, 0.003, size=n), 0.0, None)
    coupon = np.round(coupon * 400) / 400                      # quarter-point coupons
    coupon[rng.random(n) < 0.05] = 0.0                         # zero-coupon bonds
    freq = rng.choice([1, 2, 4], size=n, p=[.3, .6, .1])
    bases = list(DayCount)
    basis = [bases[k] for k in rng.choice(len(bases), size=n, p=[.6, .3, .1])]   # keep real enum members

    records, schedules = [], []
    for i in range(n):
        maturity = settle + timedelta(days=int(mat[i] * 365.25))
        bond = Bond(maturity, float(coupon[i]), int(freq[i]), basis[i])
        records.append(BondRecord(bond, int(rating[i]), int(sector[i]), float(size[i]),
                                  int(secured[i]), float(days[i]), int(trades[i])))
        schedules.append(build_schedule(bond, settle))

    p_obs = 1.0 / (1.0 + np.exp((liq - 3.0) / 0.6))            # recent trade => labelled
    observed = rng.random(n) < p_obs
    return Universe(records, schedules, curve, settle, spread, observed)


def generate_universe(n: int, seed: int, regime: str = "base", settle: date = SETTLE) -> Universe:
    if regime not in ("base", "stress", "hard"):
        raise ValueError("regime must be 'base', 'stress' or 'hard'")
    rng = np.random.default_rng(seed)
    curve = NelsonSiegel()
    spread_mult = 1.0
    if regime == "stress":
        curve = curve.shifted(100.0)
        spread_mult = 1.25

    rating, sector, mat, size, secured, days, trades, liq = _sample_covariates(rng, n)

    base = BASE_BPS[rating - 1]
    mean = (base * (0.75 + 0.10 * np.sqrt(mat)) + SECTOR_ADJ[sector] - 35.0 * secured
            + 15.0 * np.maximum(0.0, 3.2 - np.log10(size)) + 6.0 * liq * (1.0 + 0.12 * rating))
    sigma = 4.0 + 0.05 * base + 5.0 * liq
    noise = sigma * rng.standard_t(5, size=n) / np.sqrt(5.0 / 3.0)   # heavy-tailed, unit variance
    if regime == "hard":      # sector-level shocks + 3% bond-specific outliers (concept shift)
        noise = noise + rng.normal(0.0, 25.0, size=len(SECTORS))[sector]
        outlier = rng.random(n) < 0.03
        noise = np.where(outlier, noise + mean * rng.uniform(0.5, 2.0, size=n), noise)
    spread = np.maximum(mean + noise, 5.0) * spread_mult
    return _assemble_universe(rng, n, curve, settle, spread, mat, rating, sector, size, secured, days, trades, liq)


def generate_universe_factor(n: int, seed: int, settle: date = SETTLE) -> Universe:
    """Alternative DGP: market + sector factors, rating-dependent loadings, rare jumps, liquidity noise."""
    rng = np.random.default_rng(seed)
    curve = NelsonSiegel()
    rating, sector, mat, size, secured, days, trades, liq = _sample_covariates(rng, n)

    mkt = rng.normal(0.0, 1.0)
    sec_fac = rng.normal(0.0, 22.0, size=len(SECTORS))
    anchor = 28.0 * np.exp(0.38 * (rating - 1))
    mkt_loading = 10.0 + 9.0 * rating
    sec_loading = 0.7 + 0.15 * rating
    mean = (anchor * (0.82 + 0.08 * (mat ** 0.6)) + mkt_loading * mkt + sec_loading * sec_fac[sector]
            - 28.0 * secured + 18.0 * np.maximum(0.0, 3.0 - np.log10(size))
            + 7.5 * liq * (0.9 + 0.14 * rating))
    sigma = 6.0 + 0.07 * anchor + 6.0 * liq
    noise = sigma * rng.standard_t(4, size=n) / np.sqrt(2.0)
    jump = np.where(rng.random(n) < 0.04, rng.exponential(80.0 + 25.0 * rating, size=n), 0.0)
    spread = np.maximum(mean + noise + jump, 5.0)
    return _assemble_universe(rng, n, curve, settle, spread, mat, rating, sector, size, secured, days, trades, liq)
