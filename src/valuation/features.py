"""Feature engineering from term sheet + market microstructure fields."""
from __future__ import annotations

import numpy as np

from .curve import NelsonSiegel
from .synthetic import SECTORS, BondRecord
from .cashflows import Schedule

FEATURE_NAMES = ["rating", "sector", "maturity_yrs", "coupon", "coupon_minus_govt_bps",
                 "log10_issue_size", "secured", "log1p_days_since_trade", "log1p_trades_30d",
                 "zero_coupon", "govt_yield"]
RATING_COL = FEATURE_NAMES.index("rating")
SECTOR_COL = FEATURE_NAMES.index("sector")
LIQ_COL = FEATURE_NAMES.index("log1p_days_since_trade")
GROUP_COLS = {"liquidity": LIQ_COL, "sector": SECTOR_COL}
SUPPORT_COLS = (
    RATING_COL,
    FEATURE_NAMES.index("maturity_yrs"),
    FEATURE_NAMES.index("coupon"),
    FEATURE_NAMES.index("log10_issue_size"),
)


def build_features(records: list[BondRecord], schedules: list[Schedule], curve: NelsonSiegel) -> np.ndarray:
    mat = np.array([s.years_to_maturity for s in schedules])
    gov = curve.rate(mat)
    cpn = np.array([r.bond.coupon for r in records])
    cols = [
        [r.rating for r in records],
        [r.sector for r in records],
        mat,
        cpn,
        (cpn - gov) * 1e4,
        np.log10([r.issue_size_cr for r in records]),
        [r.secured for r in records],
        np.log1p([r.days_since_trade for r in records]),
        np.log1p([r.trades_30d for r in records]),
        (cpn == 0).astype(float),
        gov,
    ]
    return np.column_stack([np.asarray(c, dtype=float) for c in cols])


def ratio_design(X: np.ndarray) -> np.ndarray:
    """Sector one-hot expansion for the (linear) density-ratio classifier."""
    onehot = np.eye(len(SECTORS))[X[:, SECTOR_COL].astype(int)]
    return np.hstack([np.delete(X, SECTOR_COL, axis=1), onehot])
