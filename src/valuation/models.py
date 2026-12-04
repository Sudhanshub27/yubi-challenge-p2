"""Quantile regression bank: one gradient-boosted model per quantile level."""
from __future__ import annotations

from bisect import bisect_right

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import RATING_COL, SECTOR_COL, SUPPORT_COLS

DEFAULT_QUANTILES = (0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975)


class QuantileBank:
    def __init__(self, quantiles=DEFAULT_QUANTILES, seed: int = 0, monotone_rating: bool = True):
        self.quantiles = tuple(sorted(quantiles))
        self.seed = seed
        self.monotone_rating = monotone_rating
        self.models: dict[float, HistGradientBoostingRegressor] = {}
        self.feat_min: np.ndarray | None = None
        self.feat_max: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "QuantileBank":
        cat = np.zeros(X.shape[1], dtype=bool)
        cat[SECTOR_COL] = True
        cst = None
        if self.monotone_rating:
            cst = np.zeros(X.shape[1], dtype=int)
            cst[RATING_COL] = 1
        for q in self.quantiles:
            m = HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=250, learning_rate=0.06,
                max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=1.0,
                categorical_features=cat, monotonic_cst=cst, random_state=self.seed)
            self.models[q] = m.fit(X, y)
        self.feat_min, self.feat_max = X.min(axis=0), X.max(axis=0)
        return self

    def predict_q(self, X: np.ndarray, q: float) -> np.ndarray:
        if q in self.models:
            return self.models[q].predict(X)
        if q < self.quantiles[0] or q > self.quantiles[-1]:
            raise KeyError(f"quantile {q} outside fitted range [{self.quantiles[0]}, {self.quantiles[-1]}]")
        idx = bisect_right(self.quantiles, q)
        ql, qu = self.quantiles[idx - 1], self.quantiles[idx]
        w = (q - ql) / (qu - ql)
        return (1.0 - w) * self.models[ql].predict(X) + w * self.models[qu].predict(X)

    def interval(self, X: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(lo, median, hi) with quantile crossing removed by sorting (rearrangement)."""
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        q_lo, q_hi = round(alpha / 2, 6), round(1 - alpha / 2, 6)
        stack = np.sort(np.column_stack([self.predict_q(X, q_lo), self.predict_q(X, 0.5),
                                         self.predict_q(X, q_hi)]), axis=1)
        return stack[:, 0], stack[:, 1], stack[:, 2]

    def in_support(self, X: np.ndarray, cols=SUPPORT_COLS) -> np.ndarray:
        """True where rating, maturity, coupon, and issue size lie inside training range."""
        ok = np.ones(len(X), dtype=bool)
        for c in cols:
            ok &= (X[:, c] >= self.feat_min[c]) & (X[:, c] <= self.feat_max[c])
        return ok
