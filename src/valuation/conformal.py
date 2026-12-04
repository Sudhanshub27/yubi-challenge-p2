"""Conformalized quantile regression (CQR) with optional covariate-shift weighting.

Split CQR (Romano et al. 2019): E_i = max(lo_i - y_i, y_i - hi_i); interval
[lo - Q, hi + Q] with Q the ceil((n+1)(1-alpha))/n empirical quantile of E.
Weighted variant (Tibshirani et al. 2019): calibration scores are reweighted by the
likelihood ratio w(x) = p_target(x)/p_source(x), estimated by a logistic classifier.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ratio_design

TIE_TOL = 1e-12


def cqr_scores(y, lo, hi) -> np.ndarray:
    return np.maximum(np.asarray(lo) - np.asarray(y), np.asarray(y) - np.asarray(hi))


def _sort_scores_and_cum(scores, w_cal) -> tuple[np.ndarray, np.ndarray]:
    scores, w_cal = np.asarray(scores, float), np.asarray(w_cal, float)
    order = np.argsort(scores, kind="stable")
    return scores[order], np.cumsum(w_cal[order])


def _sorted_quantile(s_sorted: np.ndarray, cum: np.ndarray, w_test, alpha: float) -> tuple[np.ndarray, int]:
    w_test = np.atleast_1d(np.asarray(w_test, float))
    thresh = (1.0 - alpha) * (cum[-1] + w_test) * (1.0 - TIE_TOL)
    k = np.searchsorted(cum, thresh, side="left")
    capped = int(np.sum(k >= len(s_sorted)))
    return s_sorted[np.minimum(k, len(s_sorted) - 1)], capped


def weighted_conformal_quantile(scores, w_cal, w_test, alpha: float) -> tuple[np.ndarray, int]:
    """Per-test-point (1-alpha) quantile of the weighted score distribution.

    Returns (Q of shape (m,), number of test points whose quantile would be +inf and
    was capped at the largest calibration score). With all weights 1 this reduces to
    the standard split-conformal quantile.
    """
    s_sorted, cum = _sort_scores_and_cum(scores, w_cal)
    return _sorted_quantile(s_sorted, cum, w_test, alpha)


def effective_sample_size(w) -> float:
    """Kish effective sample size (sum w)^2 / sum(w^2) for importance weights."""
    w = np.asarray(w, dtype=float)
    if len(w) == 0:
        return 0.0
    s2 = float(np.sum(w * w))
    return float(np.sum(w) ** 2 / s2) if s2 > 0 else 0.0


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

    def fit_oof(self, X_source: np.ndarray, X_target: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
        """Fit full model for test inference and return out-of-fold source weights."""
        k = min(n_splits, len(X_source))
        if k < 2:
            return self.fit(X_source, X_target)(X_source)
        w_oof = np.empty(len(X_source), dtype=float)
        kf = KFold(n_splits=k, shuffle=True, random_state=seed)
        for tr_idx, va_idx in kf.split(X_source):
            fold = DensityRatio(self.w_min, self.w_max).fit(X_source[tr_idx], X_target)
            w_oof[va_idx] = fold(X_source[va_idx])
        self.fit(X_source, X_target)
        return w_oof

    def __call__(self, X: np.ndarray) -> np.ndarray:
        p = np.clip(self.clf.predict_proba(ratio_design(X))[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1.0 - p) * self.prior, self.w_min, self.w_max)


def _apply_correction(lo, hi, q):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mid = 0.5 * (lo + hi)
    return np.minimum(lo - q, mid), np.maximum(hi + q, mid)


class ConformalCQR:
    def __init__(self, alpha: float):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = alpha
        self.scores: np.ndarray | None = None
        self.w_cal: np.ndarray | None = None
        self._s_sorted: np.ndarray | None = None
        self._cum: np.ndarray | None = None
        self.last_capped = 0

    def _rebuild_cache(self) -> None:
        self._s_sorted, self._cum = _sort_scores_and_cum(self.scores, self.w_cal)

    def calibrate(self, y, lo, hi, w_cal=None, groups=None) -> "ConformalCQR":
        self.scores = cqr_scores(y, lo, hi)
        self.w_cal = np.ones_like(self.scores) if w_cal is None else np.asarray(w_cal, float)
        self._rebuild_cache()
        return self

    def update(self, y, lo, hi, w_cal=None, groups=None, max_window: int | None = None) -> "ConformalCQR":
        """Append fresh labelled calibration points with an optional FIFO sliding window."""
        if max_window is not None and max_window <= 0:
            raise ValueError("max_window must be > 0")
        if self.scores is None:
            return self.calibrate(y, lo, hi, w_cal, groups=groups)
        s_new = cqr_scores(y, lo, hi)
        w_new = np.ones_like(s_new) if w_cal is None else np.asarray(w_cal, float)
        self.scores = np.concatenate([self.scores, s_new])
        self.w_cal = np.concatenate([self.w_cal, w_new])
        if max_window is not None:
            self.scores = self.scores[-max_window:]
            self.w_cal = self.w_cal[-max_window:]
        self._rebuild_cache()
        return self

    def correction(self, w_test=None, m: int = 1, groups=None) -> np.ndarray:
        w_test = np.ones(m) if w_test is None else w_test
        q, self.last_capped = _sorted_quantile(self._s_sorted, self._cum, w_test, self.alpha)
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
        self._bucket_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _buckets(self, groups) -> np.ndarray:
        if self.edges is None:
            return np.asarray(groups, dtype=int)
        return np.digitize(np.asarray(groups, float), self.edges)

    def _rebuild_cache(self) -> None:
        super()._rebuild_cache()
        self._bucket_cache = {}
        if self.bucket is not None:
            for b in np.unique(self.bucket):
                sel = self.bucket == b
                if sel.sum() >= self.min_bucket:
                    self._bucket_cache[int(b)] = _sort_scores_and_cum(self.scores[sel], self.w_cal[sel])

    def calibrate(self, y, lo, hi, w_cal=None, groups=None) -> "MondrianCQR":
        self.bucket = self._buckets(groups)
        super().calibrate(y, lo, hi, w_cal)
        return self

    def update(self, y, lo, hi, w_cal=None, groups=None, max_window: int | None = None) -> "MondrianCQR":
        if self.scores is None:
            return self.calibrate(y, lo, hi, w_cal, groups=groups)
        b_new = self._buckets(groups)
        self.bucket = np.concatenate([self.bucket, b_new])
        if max_window is not None and max_window > 0:
            self.bucket = self.bucket[-max_window:]
        super().update(y, lo, hi, w_cal, groups=groups, max_window=max_window)
        return self

    def correction(self, w_test=None, m: int = 1, groups=None) -> np.ndarray:
        b_t = self._buckets(groups)
        w_test = np.ones(len(b_t)) if w_test is None else np.asarray(w_test, float)
        q, capped = np.empty(len(b_t)), 0
        for b in np.unique(b_t):
            s_b, cum_b = self._bucket_cache.get(int(b), (self._s_sorted, self._cum))
            m_b = b_t == b
            q[m_b], c = _sorted_quantile(s_b, cum_b, w_test[m_b], self.alpha)
            capped += c
        self.last_capped = capped
        return q

    def widen(self, lo, hi, w_test=None, groups=None):
        q = self.correction(w_test, m=len(lo), groups=groups)
        return _apply_correction(lo, hi, q)
