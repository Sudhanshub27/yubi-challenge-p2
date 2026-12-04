"""End-to-end valuation engine: features -> quantile bank -> conformal -> price."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np

from .cashflows import Schedule, build_schedule
from .conformal import ConformalCQR, DensityRatio, MondrianCQR
from .curve import NelsonSiegel
from .features import GROUP_COLS, LIQ_COL, build_features
from .models import DEFAULT_QUANTILES, QuantileBank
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
                 mondrian: bool = False, mondrian_by: str = "liquidity", monotone_rating: bool = True):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if mondrian_by not in GROUP_COLS:
            raise ValueError(f"mondrian_by must be one of {tuple(GROUP_COLS)}, got {mondrian_by!r}")
        self.curve, self.settle, self.alpha, self.seed = curve, settle, alpha, seed
        self.mondrian, self.mondrian_by = mondrian, mondrian_by
        self._group_col = GROUP_COLS[mondrian_by]
        qs = tuple(sorted({*DEFAULT_QUANTILES, round(alpha / 2, 6), 0.5, round(1 - alpha / 2, 6)}))
        self.bank = QuantileBank(quantiles=qs, seed=seed, monotone_rating=monotone_rating)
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
        if X_unlabelled is not None:                       # covariate-shift correction (OOF calibration weights)
            self.ratio = DensityRatio()
            w_all = self.ratio.fit_oof(np.vstack([X_train, X_cal]), X_unlabelled, seed=self.seed)
            w_cal = w_all[len(X_train):]
        self.conformal = self._new_conformal(X_cal)
        self.conformal.calibrate(y_cal, lo, hi, w_cal, groups=X_cal[:, self._group_col])
        return self

    def recalibrate(self, X_new, y_new, X_unlabelled=None) -> None:
        """Live adaptation: refresh only the conformal layer (and optional shift ratio) with fresh labelled bonds."""
        lo, _, hi = self.bank.interval(X_new, self.alpha)
        w_cal = None
        if X_unlabelled is not None:
            self.ratio = DensityRatio()
            w_cal = self.ratio.fit_oof(X_new, X_unlabelled, seed=self.seed)
        else:
            self.ratio = None
        self.conformal = self._new_conformal(X_new)
        self.conformal.calibrate(y_new, lo, hi, w_cal, groups=X_new[:, self._group_col])

    def stream_update(self, X_new, y_new, max_window: int = 500, X_unlabelled=None) -> None:
        """Incremental live adaptation: append fresh labels into a sliding conformal window."""
        lo, _, hi = self.bank.interval(X_new, self.alpha)
        if X_unlabelled is not None:
            self.ratio = DensityRatio().fit(X_new, X_unlabelled)
        w_new = self.ratio(X_new) if self.ratio is not None else None
        self.conformal.update(y_new, lo, hi, w_cal=w_new, groups=X_new[:, self._group_col], max_window=max_window)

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
        m = len(schedules)
        if m == 0:
            return np.empty((0, 3), dtype=float)
        if m == 1:
            s = schedules[0]
            g = float(self.curve.rate(s.years_to_maturity))
            return clean_from_yields(s, g + np.array([hi[0], med[0], lo[0]]) / 1e4)[None, :]
        k_max = max(s.n_remaining for s in schedules)
        cf = np.zeros((m, k_max), dtype=float)
        exp = np.zeros((m, k_max), dtype=float)
        freq = np.empty((m, 1), dtype=float)
        acc = np.empty((m, 1), dtype=float)
        ytm = np.empty(m, dtype=float)
        for i, s in enumerate(schedules):
            n = s.n_remaining
            cf[i, :n] = s.cashflows
            exp[i, :n] = s.exponents
            freq[i, 0] = s.freq
            acc[i, 0] = s.accrued
            ytm[i] = s.years_to_maturity
        g = self.curve.rate(ytm)
        ys = g[:, None] + np.column_stack([hi, med, lo]) / 1e4
        base = 1.0 + ys / freq
        if np.any(base <= 0):
            raise ValueError("yield too negative: 1 + y/f must be positive")
        dirty = np.sum(cf[:, None, :] * base[:, :, None] ** (-exp[:, None, :]), axis=2)
        return dirty - acc    # columns: price_lo, price_pt, price_hi

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": 1, "valuer": self}, out)
        return out

    @classmethod
    def load(cls, path: str | Path) -> "Valuer":
        payload = joblib.load(path)
        if not isinstance(payload, dict) or not isinstance(payload.get("valuer"), cls):
            raise ValueError("invalid Valuer artifact")
        return payload["valuer"]

    def value(self, records: list[BondRecord]) -> list[Valuation]:
        schedules = [build_schedule(r.bond, self.settle) for r in records]
        X = build_features(records, schedules, self.curve)
        lo, med, hi, ok = self.predict_spreads(X)
        prices = self.spreads_to_prices(schedules, lo, med, hi)
        return [Valuation(p[0], p[1], p[2], lo[i], med[i], hi[i],
                          float(self.curve.rate(schedules[i].years_to_maturity)) + med[i] / 1e4,
                          bool(ok[i]), 1 - self.alpha)
                for i, p in enumerate(prices)]
