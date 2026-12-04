"""Conformalized quantile regression (CQR) with optional covariate-shift weighting.

Split CQR (Romano et al. 2019): E_i = max(lo_i - y_i, y_i - hi_i); interval
[lo - Q, hi + Q] with Q the ceil((n+1)(1-alpha))/n empirical quantile of E.
Weighted variant (Tibshirani et al. 2019): calibration scores are reweighted by the
likelihood ratio w(x) = p_target(x)/p_source(x), estimated by a logistic classifier.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ratio_design

TIE_TOL = 1e-12


def cqr_scores(y, lo, hi) -> np.ndarray:
    return np.maximum(np.asarray(lo) - np.asarray(y), np.asarray(y) - np.asarray(hi))


def weighted_conformal_quantile(scores, w_cal, w_test, alpha: float) -> tuple[np.ndarray, int]:
    """Per-test-point (1-alpha) quantile of the weighted score distribution.

    Returns (Q of shape (m,), number of test points whose quantile would be +inf and
    was capped at the largest calibration score). With all weights 1 this reduces to
    the standard split-conformal quantile.
    """
    scores, w_cal = np.asarray(scores, float), np.asarray(w_cal, float)
    w_test = np.atleast_1d(np.asarray(w_test, float))
    order = np.argsort(scores, kind="stable")
    s_sorted, cum = scores[order], np.cumsum(w_cal[order])
    thresh = (1.0 - alpha) * (cum[-1] + w_test) * (1.0 - TIE_TOL)
    k = np.searchsorted(cum, thresh, side="left")
    capped = int(np.sum(k >= len(s_sorted)))
    return s_sorted[np.minimum(k, len(s_sorted) - 1)], capped


class DensityRatio:
    """w(x) = p_target(x) / p_source(x) via probabilistic classification (features only)."""

    def __init__(self, w_min: float = 0.01, w_max: float = 50.0):
        self.w_min, self.w_max = w_min, w_max
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        self.prior = 1.0

    def fit(self, X_source: np.ndarray, X_target: np.ndarray) -> "DensityRatio":
        X = np.vstack([ratio_design(X_source), ratio_design(X_target)])
        y = np.r_[np.zeros(len(X_source)), np.ones(len(X_target))]
        self.clf.fit(X, y)
        self.prior = len(X_source) / len(X_target)
        return self

    def __call__(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.clf.predict_proba(ratio_design(X))[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1.0 - p) * self.prior, self.w_min, self.w_max)


def _apply_correction(lo, hi, q):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mid = 0.5 * (lo + hi)
    return np.minimum(lo - q, mid), np.maximum(hi + q, mid)


class ConformalCQR:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.scores: np.ndarray | None = None
        self.w_cal: np.ndarray | None = None
        self.last_capped = 0

    def calibrate(self, y, lo, hi, w_cal=None, groups=None) -> "ConformalCQR":
        self.scores = cqr_scores(y, lo, hi)
        self.w_cal = np.ones_like(self.scores) if w_cal is None else np.asarray(w_cal, float)
        return self

    def correction(self, w_test=None, m: int = 1, groups=None) -> np.ndarray:
        w_test = np.ones(m) if w_test is None else w_test
        q, self.last_capped = weighted_conformal_quantile(self.scores, self.w_cal, w_test, self.alpha)
        return q

    def widen(self, lo, hi, w_test=None, groups=None):
        q = self.correction(w_test, m=len(lo))
        return _apply_correction(lo, hi, q)


class MondrianCQR(ConformalCQR):
    """Per-group (e.g. liquidity bucket) conformal correction: coverage holds within each bucket.

    Buckets with fewer than ``min_bucket`` calibration points fall back to the pooled scores.
    """

    def __init__(self, alpha: float, edges=None, min_bucket: int = 50):
        super().__init__(alpha)
        self.edges = None if edges is None else list(edges)
        self.min_bucket = min_bucket
        self.bucket: np.ndarray | None = None

    def _buckets(self, groups) -> np.ndarray:
        if self.edges is None:
            return np.asarray(groups, dtype=int)
        return np.digitize(np.asarray(groups, float), self.edges)

    def calibrate(self, y, lo, hi, w_cal=None, groups=None) -> "MondrianCQR":
        super().calibrate(y, lo, hi, w_cal)
        self.bucket = self._buckets(groups)
        return self

    def correction(self, w_test=None, m: int = 1, groups=None) -> np.ndarray:
        b_t = self._buckets(groups)
        w_test = np.ones(len(b_t)) if w_test is None else np.asarray(w_test, float)
        q, capped = np.empty(len(b_t)), 0
        for b in np.unique(b_t):
            sel = self.bucket == b
            if sel.sum() < self.min_bucket:
                sel = np.ones_like(sel)
            m_b = b_t == b
            q[m_b], c = weighted_conformal_quantile(self.scores[sel], self.w_cal[sel], w_test[m_b], self.alpha)
            capped += c
        self.last_capped = capped
        return q

    def widen(self, lo, hi, w_test=None, groups=None):
        q = self.correction(w_test, m=len(lo), groups=groups)
        return _apply_correction(lo, hi, q)
