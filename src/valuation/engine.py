"""End-to-end valuation engine: features -> quantile bank -> conformal -> price."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from .cashflows import Schedule, build_schedule
from .conformal import ConformalCQR, DensityRatio, MondrianCQR
from .curve import NelsonSiegel
from .features import GROUP_COLS, LIQ_COL, build_features
from .models import QuantileBank
from .pricing import clean_from_yields
from .synthetic import BondRecord


@dataclass(frozen=True)
class Valuation:
    price_lo: float
    price_pt: float
    price_hi: float
    spread_lo_bps: float
    spread_pt_bps: float
    spread_hi_bps: float
    yield_pt: float
    in_support: bool
    confidence: float


class Valuer:
    """Fit on labelled (recently traded) bonds, value any bond with a calibrated interval."""

    def __init__(self, curve: NelsonSiegel, settle: date, alpha: float = 0.10, seed: int = 0,
                 mondrian: bool = False, mondrian_by: str = "liquidity"):
        if mondrian_by not in GROUP_COLS:
            raise ValueError(f"mondrian_by must be one of {tuple(GROUP_COLS)}, got {mondrian_by!r}")
        self.curve, self.settle, self.alpha, self.seed = curve, settle, alpha, seed
        self.mondrian, self.mondrian_by = mondrian, mondrian_by
        self._group_col = GROUP_COLS[mondrian_by]
        self.bank = QuantileBank(seed=seed)
        self.conformal = ConformalCQR(alpha)
        self.ratio: DensityRatio | None = None

    def _new_conformal(self, X_cal):
        if self.mondrian:
            if self.mondrian_by == "sector":
                return MondrianCQR(self.alpha, edges=None)
            return MondrianCQR(self.alpha, list(np.quantile(X_cal[:, LIQ_COL], [.25, .5, .75])))
        return ConformalCQR(self.alpha)

    # ---- training -------------------------------------------------------------------
    def fit(self, X_train, y_train, X_cal, y_cal, X_unlabelled=None) -> "Valuer":
        self.bank.fit(X_train, y_train)
        lo, _, hi = self.bank.interval(X_cal, self.alpha)
        w_cal = None
        if X_unlabelled is not None:                       # covariate-shift correction
            self.ratio = DensityRatio().fit(np.vstack([X_train, X_cal]), X_unlabelled)
            w_cal = self.ratio(X_cal)
        self.conformal = self._new_conformal(X_cal)
        self.conformal.calibrate(y_cal, lo, hi, w_cal, groups=X_cal[:, self._group_col])
        return self

    def recalibrate(self, X_new, y_new) -> None:
        """Live adaptation: refresh only the conformal layer with fresh labelled bonds."""
        lo, _, hi = self.bank.interval(X_new, self.alpha)
        self.conformal = self._new_conformal(X_new)
        self.conformal.calibrate(y_new, lo, hi, groups=X_new[:, self._group_col])
        self.ratio = None

    # ---- inference ------------------------------------------------------------------
    def predict_spreads(self, X: np.ndarray):
        lo, med, hi = self.bank.interval(X, self.alpha)
        w = self.ratio(X) if self.ratio is not None else None
        lo, hi = self.conformal.widen(lo, hi, w, groups=X[:, self._group_col])
        lo = np.maximum(lo, 0.0)                           # credit spreads are non-negative
        hi = np.maximum(hi, lo)
        med = np.clip(np.maximum(med, 0.0), lo, hi)
        return lo, med, hi, self.bank.in_support(X)

    def spreads_to_prices(self, schedules: list[Schedule], lo, med, hi):
        """Monotone map: higher spread => higher yield => lower price (so price_lo <- spread_hi)."""
        out = np.empty((len(schedules), 3))
        for i, s in enumerate(schedules):
            g = float(self.curve.rate(s.years_to_maturity))
            ys = g + np.array([hi[i], med[i], lo[i]]) / 1e4
            out[i] = clean_from_yields(s, ys)
        return out    # columns: price_lo, price_pt, price_hi

    def value(self, records: list[BondRecord]) -> list[Valuation]:
        schedules = [build_schedule(r.bond, self.settle) for r in records]
        X = build_features(records, schedules, self.curve)
        lo, med, hi, ok = self.predict_spreads(X)
        prices = self.spreads_to_prices(schedules, lo, med, hi)
        return [Valuation(p[0], p[1], p[2], lo[i], med[i], hi[i],
                          float(self.curve.rate(schedules[i].years_to_maturity)) + med[i] / 1e4,
                          bool(ok[i]), 1 - self.alpha)
                for i, p in enumerate(prices)]
